"""Цепочка вызовов на DEBUG: декоратор @traced."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from inverum.core import observability
from inverum.core.config import LoggingConfig
from inverum.core.models import Chunk, ScoredChunk
from inverum.core.observability import brief, setup_logging, submit_with_context, traced


@traced
def inner(question: str, api_key: str = "s3cr3t") -> int:
    return len(question)


@traced
def outer(question: str, hits: list[ScoredChunk]) -> dict[str, Any]:
    return {"n": inner(question, api_key="k"), "hits": hits}


@traced(skip=("settings",))
def configured(question: str, settings: dict[str, Any]) -> str:
    return question


@traced
def broken() -> None:
    raise ValueError("сломалось")


@traced
def parallel(n: int) -> list[int]:
    with ThreadPoolExecutor(2) as pool:
        return [f.result() for f in [submit_with_context(pool, inner, "x" * i) for i in range(n)]]


def hit(n: int) -> ScoredChunk:
    chunk = Chunk(chunk_id=f"d:c{n}", doc_id="d", seq=n, text="текст", context="", content_hash=str(n))
    return ScoredChunk(chunk=chunk, score=0.5, rank=n, retriever="bm25")


@pytest.fixture
def log_file(tmp_path: Path) -> Any:
    def setup(level: str = "DEBUG", payloads: bool = True) -> Path:
        path = tmp_path / "app.jsonl"
        setup_logging(LoggingConfig(level=level, console=False, log_payloads=payloads), log_file=path)
        return path

    yield setup
    setup_logging(LoggingConfig(level="WARNING", console=False))  # не оставлять DEBUG другим тестам


def records(path: Path) -> list[dict[str, Any]]:
    for handler in logging.getLogger().handlers:
        handler.flush()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r.get("event") in ("call", "return", "raise")]


def test_chain_links_calls_and_shows_arguments(log_file: Any) -> None:
    path = log_file()
    outer("что такое TCP", [hit(i) for i in range(7)])
    rows = records(path)
    assert [(r["event"], r["fn"], r["depth"]) for r in rows] == [
        ("call", "outer", 0),
        ("call", "inner", 1),
        ("return", "inner", 1),
        ("return", "outer", 0),
    ]
    call_outer, call_inner = rows[0], rows[1]
    assert call_inner["parent"] == call_outer["call_id"] and call_outer["parent"] is None
    assert call_outer["args"]["question"] == "что такое TCP"
    assert call_outer["args"]["hits"] == {"n": 7, "head": ["d:c0@0.5000", "d:c1@0.5000", "d:c2@0.5000"]}
    assert call_inner["args"]["api_key"] == "***"  # секреты не пишутся никогда
    assert rows[2]["result"] == 13 and rows[3]["ms"] >= 0


def test_payloads_off_hides_texts(log_file: Any) -> None:
    path = log_file(payloads=False)
    inner("персональные данные")
    args = records(path)[0]["args"]
    assert args["question"].startswith("sha1:") and "персональные" not in json.dumps(args, ensure_ascii=False)


def test_exception_is_logged_and_reraised(log_file: Any) -> None:
    path = log_file()
    with pytest.raises(ValueError):
        broken()
    assert [(r["event"], r.get("error")) for r in records(path)] == [
        ("call", None),
        ("raise", "ValueError: сломалось"),
    ]


def test_threads_keep_parent(log_file: Any) -> None:
    path = log_file()
    parallel(2)
    rows = records(path)
    root = next(r["call_id"] for r in rows if r["fn"] == "parallel" and r["event"] == "call")
    assert {r["parent"] for r in rows if r["fn"] == "inner"} == {root}


def test_silent_above_debug(log_file: Any) -> None:
    path = log_file(level="INFO")
    outer("вопрос", [])
    assert records(path) == []


def test_brief_keeps_logs_small() -> None:
    long = "а" * 1000
    assert brief(long).endswith("…(+700)")
    assert brief({"password": "x", "k": [1, 2]}) == {"password": "***", "k": [1, 2]}
    assert brief(observability) == "<module>"  # компонент — только имя типа
    nested = brief({"a": {"b": {"c": 1}}})
    assert nested == {"a": {"b": "<dict>"}}


def test_skip_hides_repeated_settings(log_file: Any) -> None:
    path = log_file()
    configured("вопрос", {"большие": "настройки"})
    assert records(path)[0]["args"] == {"question": "вопрос"}


def test_console_level_separate_from_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "app.jsonl"
    cfg = LoggingConfig(level="DEBUG", console=True, console_level="INFO")
    setup_logging(cfg, log_file=path)
    try:
        inner("вопрос")
        observability.get_logger("inverum.test").info("видно_в_консоли")
        assert [r["event"] for r in records(path)] == ["call", "return"]  # в файл — вся цепочка
        console = capsys.readouterr().err
        assert "видно_в_консоли" in console and "→ inner" not in console  # в консоль — только INFO
    finally:
        setup_logging(LoggingConfig(level="WARNING", console=False))
