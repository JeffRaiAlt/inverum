"""Каркас: направление зависимостей, конфиг, корреляция логов."""

from __future__ import annotations

import ast
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from inverum.core.config import AppConfig, LoggingConfig, load_config
from inverum.core.errors import ConfigError
from inverum.core.observability import bind_context, get_logger, setup_logging, submit_with_context

SRC = Path(__file__).parents[1] / "src" / "inverum"
# подпакеты-реализации знают только inverum.core; связывает их inverum.pipeline
LEAVES = {"ingest", "triage", "chunking", "index", "llm", "answer", "external", "eval", "ui", "client"}
EXTRA = {"ui": {"client"}}  # интерфейс ходит в сервис только через HTTP-клиент


def imported_subpackages(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("inverum."):
            names.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            names.update(a.name.split(".")[1] for a in node.names if a.name.startswith("inverum."))
    return names


@pytest.mark.parametrize("package", sorted(LEAVES | {"core"}))
def test_dependencies_point_to_core(package: str) -> None:
    allowed = {"core", package, *EXTRA.get(package, ())}
    for path in (SRC / package).rglob("*.py"):
        wrong = imported_subpackages(path) - allowed
        assert not wrong, f"{path.relative_to(SRC)} импортирует {wrong}"


def test_experimental_is_isolated() -> None:
    """Экспериментальные режимы расширяют ядро, поиск и ответ; о них знает только pipeline."""
    for path in (SRC / "experimental").rglob("*.py"):
        wrong = imported_subpackages(path) - {"core", "index", "answer", "experimental"}
        assert not wrong, f"{path.relative_to(SRC)} импортирует {wrong}"
    users = {p.relative_to(SRC).parts[0] for p in SRC.rglob("*.py") if "experimental" in imported_subpackages(p)}
    assert users <= {"pipeline", "experimental"}


def test_config_typo_is_an_error(tmp_path: Path) -> None:
    cfg = tmp_path / "c.toml"
    cfg.write_text('[source]\nroot = "x"\n[retrieval]\nk = 5\nfusoin = { k = 60 }\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="retrieval.fusoin"):
        load_config(cfg)


def test_config_overrides(tmp_path: Path) -> None:
    cfg = tmp_path / "c.toml"
    cfg.write_text('[source]\nroot = "x"\n', encoding="utf-8")
    loaded = load_config(cfg, ["retrieval.k=7", "llm.model=qwen3:8b", "eval.ks=[1, 10]"])
    assert (loaded.retrieval.k, loaded.llm.model, loaded.eval.ks) == (7, "qwen3:8b", [1, 10])


def test_build_hash_ignores_runtime_and_dataset_path() -> None:
    a = AppConfig.model_validate({"source": {"root": "a"}})
    b = AppConfig.model_validate({"source": {"root": "b"}, "llm": {"model": "другая"}, "retrieval": {"k": 9}})
    c = AppConfig.model_validate({"source": {"root": "a"}, "chunking": {"max_tokens": 200}})
    assert a.build_config_hash() == b.build_config_hash() != c.build_config_hash()
    d = AppConfig.model_validate({"source": {"root": "a"}, "normalize": {"detect_sections": False}})
    assert a.build_config_hash() != d.build_config_hash()


def test_trace_id_reaches_worker_threads(tmp_path: Path) -> None:
    log_file = tmp_path / "app.jsonl"
    setup_logging(LoggingConfig(console=False), log_file=log_file)
    log = get_logger("inverum.test")
    with bind_context(trace_id="t-123"), ThreadPoolExecutor(2) as pool:
        submit_with_context(pool, lambda: log.info("from_worker", api_key="секрет")).result()
    logging.shutdown()
    record = json.loads(log_file.read_text(encoding="utf-8").splitlines()[-1])
    assert record["event"] == "from_worker" and record["trace_id"] == "t-123"
    assert record["api_key"] == "***"


def test_console_log_time_first_and_build_id_once(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging(LoggingConfig())
    log = get_logger("inverum.test")
    with bind_context(build_id="b-1"):
        log.info("one")
        log.info("two")
    with bind_context(build_id="b-2"):
        log.info("three")
    lines = [line for line in capsys.readouterr().err.splitlines() if "inverum.test" in line]
    setup_logging(LoggingConfig(console=False))
    assert all(re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} \[info", line) for line in lines), lines
    assert ["build_id=" in line for line in lines] == [True, False, True]
    assert not any("ts=" in line for line in lines)
