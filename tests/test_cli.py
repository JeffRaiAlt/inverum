"""Команды для работы без оболочки ОС: журнал оценок, трейсы, запросы к сервису."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from conftest import make_config
from fastapi.testclient import TestClient
from test_rerank import GOOD
from typer.testing import CliRunner

import inverum.client
import inverum.pipeline.cli
from inverum.index.embedders import HashEmbedder
from inverum.llm.fake import FakeLLMClient
from inverum.pipeline.cli import app
from inverum.pipeline.service import ServiceState, create_app

runner = CliRunner()


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Временный каталог конфигов вместо configs/: команды без -c берут из него inverum.toml."""
    path = tmp_path / "inverum.toml"
    var = (tmp_path / "var").as_posix()
    path.write_text(f'[paths]\nvar = "{var}"\n[source]\nroot = "x"\n[logging]\nconsole = false\n', encoding="utf-8")
    monkeypatch.setattr(inverum.pipeline.cli, "CONFIGS", tmp_path)
    return path


def test_config_option_picks_file(config: Path, tmp_path: Path) -> None:
    """-c: короткое имя ищется в каталоге конфигов, путь к toml берётся как есть; по умолчанию — inverum."""
    from inverum.pipeline.cli import config_path

    assert config_path("inverum") == tmp_path / "inverum.toml"
    assert config_path("fast") == tmp_path / "fast.toml"
    assert config_path("D:/x/my.toml") == Path("D:/x/my.toml")
    # наследник меняет один ключ — сообщение «оценок ещё не было» показывает, чей paths.var взят
    var = (tmp_path / "var-fast").as_posix()
    (tmp_path / "fast.toml").write_text(f'extends = "inverum.toml"\n[paths]\nvar = "{var}"\n', encoding="utf-8")
    assert "var-fast" in runner.invoke(app, ["experiments", "-c", "fast"]).output
    assert "var-fast" not in runner.invoke(app, ["experiments"]).output
    failed = runner.invoke(app, ["experiments", "-c", "нет"])
    assert failed.exit_code == 2 and "конфиг не найден" in failed.output


def test_trace_shows_stages_of_last_request(config: Path, tmp_path: Path) -> None:
    traces = tmp_path / "var" / "logs" / "traces" / "traces.jsonl"
    traces.parent.mkdir(parents=True)
    rows = [{"trace_id": f"t{n}", "ts": "2026-12-10T10:00:00", "query": {"text": f"вопрос {n}"},
             "stages": [{"stage": "gate", "status": "ok", "ms": 0, "top_score": 0.01, "passed": False}],
             "result": {"status": "refused", "refusal_reason": "low_relevance"}, "timings_ms": {"total": 5}}
            for n in range(3)]  # fmt: skip
    traces.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    out = runner.invoke(app, ["trace"]).output
    assert "t2" in out and "t1" not in out and "passed=False" in out and "refused (low_relevance)" in out
    assert "t1" in runner.invoke(app, ["trace", "t1"]).output
    assert runner.invoke(app, ["trace", "--last", "2"]).output.count("итог:") == 2
    assert runner.invoke(app, ["trace", "нет"]).exit_code == 2


def test_experiments_lists_registry(config: Path, tmp_path: Path) -> None:
    registry = tmp_path / "var" / "registry" / "experiments.jsonl"
    registry.parent.mkdir(parents=True)
    metrics = {"docs.rerank.hit_rate@5": 1.0, "docs.rerank.recall@5": 0.95, "status_agreement": 0.9}
    row = {"ts": "2026-12-10T10:00:00", "label": "base", "exp_id": "e1", "build_id": "b1", "metrics": metrics}
    registry.write_text(json.dumps(row) + "\n", encoding="utf-8")
    out = runner.invoke(app, ["experiments"]).output
    assert "base" in out and "e1" in out and "0.950" in out and "0.900" in out


def test_api_commands_call_running_service(
    config: Path, tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = make_config(tmp_path, dataset, serve={"ui": False})
    service = TestClient(create_app(ServiceState(cfg, None, embedder=HashEmbedder(dim=512),
                                                 llm=FakeLLMClient([GOOD] * 5))))  # fmt: skip

    def proxy(request: httpx.Request) -> httpx.Response:
        r = service.request(request.method, request.url.path, content=request.content, headers=dict(request.headers))
        return httpx.Response(r.status_code, content=r.content, headers=r.headers)

    real = inverum.client.ApiClient
    monkeypatch.setattr(inverum.client, "ApiClient", lambda url: real(url, transport=httpx.MockTransport(proxy)))

    def api(*args: str) -> dict:
        result = runner.invoke(app, ["api", *args])
        assert result.exit_code == 0, result.output
        return json.loads(result.output)

    assert api("health")["index_ready"] is False
    assert api("index")["documents_indexed"] == 3
    assert api("ask", "Какой таймаут?", "-k", "2")["status"] == "answered"
    assert len(api("search", "таймаут", "-k", "1")["retrieved"]) == 1
    assert api("set", "retrieval.k=3")["changes"] == ["--set retrieval.k=3"]
    failed = runner.invoke(app, ["api", "set", "retrieval.k=много"])
    assert failed.exit_code == 2 and "HTTP 400" in failed.output
