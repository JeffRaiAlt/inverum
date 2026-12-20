"""Кэш ответов /ask: повтор того же вопроса — без поиска и LLM; другой индекс, настройки или сбой — заново."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import make_config
from fastapi.testclient import TestClient
from test_rerank import GOOD

from inverum.core.errors import LLMUnavailable
from inverum.index.embedders import HashEmbedder
from inverum.llm.fake import FakeLLMClient
from inverum.pipeline.answer_cache import AnswerCache, cacheable, normalize
from inverum.pipeline.service import ServiceState, create_app

Q = "Какой таймаут?"


def service(tmp_path: Path, dataset: Path, replies: list, **answer: object) -> tuple[TestClient, FakeLLMClient]:
    cfg = make_config(tmp_path, dataset, serve={"ui": False}, answer=answer)
    llm = FakeLLMClient(replies)
    client = TestClient(create_app(ServiceState(cfg, None, embedder=HashEmbedder(dim=512), llm=llm)))
    assert client.post("/index", json={}).status_code == 200
    return client, llm


def test_repeat_question_comes_from_cache(tmp_path: Path, dataset: Path) -> None:
    client, llm = service(tmp_path, dataset, [GOOD] * 10)
    first = client.post("/ask", json={"question": Q}).json()
    again = client.post("/ask", json={"question": "  какой   ТАЙМАУТ? "}).json()  # регистр и пробелы не важны
    assert first["detail"]["cached"] is False and again["detail"]["cached"] is True
    assert len(llm.calls) == 1  # повтор не дошёл до LLM
    assert again["answer"] == first["answer"] and again["trace_id"] == first["trace_id"]  # трейс исходного ответа

    client.post("/ask", json={"question": Q, "top_k": 3})  # другой top_k — другой ответ
    client.put("/admin/config", json={"values": {"retrieval.k": 2}})  # другие настройки — старый ответ не годится
    assert client.post("/ask", json={"question": Q}).json()["detail"]["cached"] is False
    client.post("/index", json={})  # переиндексация очищает кэш
    assert client.post("/ask", json={"question": Q}).json()["detail"]["cached"] is False
    assert len(llm.calls) == 4


def test_cache_can_be_disabled(tmp_path: Path, dataset: Path) -> None:
    client, llm = service(tmp_path, dataset, [GOOD] * 10, cache=False)
    for _ in range(2):
        assert client.post("/ask", json={"question": Q}).json()["detail"]["cached"] is False
    assert len(llm.calls) == 2


def test_failures_are_not_cached(tmp_path: Path, dataset: Path) -> None:
    """LLM недоступна — следующий такой же вопрос снова идёт в LLM, а не получает закэшированный сбой."""
    client, llm = service(tmp_path, dataset, [LLMUnavailable("connection refused"), GOOD])
    assert client.post("/ask", json={"question": Q}).json()["status"] == "error"
    recovered = client.post("/ask", json={"question": Q}).json()
    assert recovered["status"] == "answered" and recovered["detail"]["cached"] is False
    assert len(llm.calls) == 2


def test_cache_limits_and_external_ttl() -> None:
    now = [0.0]
    cache = AnswerCache(max_entries=2, external_ttl_s=10, clock=lambda: now[0])
    local = {"status": "answered", "external_source": {"used": False, "status": "disabled"}}
    wiki = {"status": "answered", "external_source": {"used": True, "status": "ok", "tools": [{"status": "ok"}]}}
    assert cache.put("a", local) and cache.put("w", wiki)
    now[0] = 11  # ответ с внешними данными устарел, локальный — нет
    assert cache.get("w") is None and cache.get("a") == local
    cache.put("b", local)
    cache.put("c", local)  # больше max_entries — вытесняется давний
    assert cache.get("a") is None and len(cache) == 2

    failed = {"status": "answered", "external_source": {"used": False, "tools": [{"status": "unavailable"}]}}
    assert not cacheable(failed) and not cacheable({"status": "error"})
    assert normalize(" Ёлка \t ПАЛКА ") == "елка палка"  # «ё», регистр, любые пробелы


@pytest.mark.parametrize("q", ["Какой таймаут?", "какой  таймаут?", "КАКОЙ ТАЙМАУТ?"])
def test_normalize_same_question(q: str) -> None:
    assert normalize(q) == "какой таймаут?"


def test_chat_marks_cached_answer() -> None:
    pytest.importorskip("gradio")
    from inverum.ui.tabs import chat

    data = {"answer": "30 секунд.", "status": "answered", "detail": {"cached": True}}
    assert chat.format_answer(data).endswith("*Статус: ответ · из кэша*")
    assert chat.format_answer({**data, "detail": {"cached": False}}).endswith("*Статус: ответ*")
