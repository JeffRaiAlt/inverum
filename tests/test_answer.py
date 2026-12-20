from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from inverum.answer.answerer import Answerer
from inverum.answer.context import ContextBuilder
from inverum.answer.planner import Planner
from inverum.answer.prompts import PromptTemplate
from inverum.answer.validators import VALIDATORS
from inverum.core.errors import ConfigError, LLMBadRequest, LLMUnavailable
from inverum.core.interfaces import GenParams, Message
from inverum.core.models import Chunk, ScoredChunk
from inverum.core.observability import MemoryTraceSink
from inverum.llm.fake import FakeLLMClient
from inverum.llm.openai_compatible import OpenAICompatibleClient

PROMPT = Path(__file__).parents[1] / "prompts" / "answer" / "v1"
CHUNK = Chunk(
    chunk_id="reg:c0001",
    doc_id="reg",
    seq=1,
    text="Таймаут соединения составляет 30 секунд.",
    context="",
    content_hash="h",
    meta={"citation": "Регламент, 2.1. Таймауты", "source_path": "reg.docx"},
)


class _Retriever:
    name = "fixed"

    def __init__(self, hits: list[Chunk]) -> None:
        self.hits = hits

    def retrieve(self, query: str, k: int = 4) -> list[ScoredChunk]:
        return [ScoredChunk(chunk=c, score=0.5, rank=i, retriever="fixed") for i, c in enumerate(self.hits, 1)]


def make(
    replies: list, hits: list[Chunk] | None = None, log_payloads: bool = True
) -> tuple[Planner, MemoryTraceSink, FakeLLMClient]:
    sink = MemoryTraceSink()
    llm = FakeLLMClient(replies)
    answerer = Answerer(
        llm=llm,
        prompt=PromptTemplate(PROMPT),
        context_builder=ContextBuilder(4000),
        validators=VALIDATORS,
        log_payloads=log_payloads,
    )
    retriever = _Retriever([CHUNK] if hits is None else hits)
    return Planner(retriever, answerer, sink, log_payloads=log_payloads), sink, llm


GOOD = json.dumps(
    {"answerable": True, "answer": "Таймаут — 30 секунд [1].", "citations": [{"source": 1, "quote": "30 секунд"}]},
    ensure_ascii=False,
)


def stages(sink: MemoryTraceSink) -> list[str]:
    return [s["stage"] for s in sink.traces[-1]["stages"]]


def test_answer_with_citation() -> None:
    answerer, sink, llm = make([GOOD])
    answer = answerer.ask("Какой таймаут?")
    assert answer.status == "answered"
    assert answer.citations[0].chunk_id == "reg:c0001" and answer.citations[0].quote == "30 секунд"
    assert answer.checks == {"schema": "ok", "citations_exist": "ok", "quotes_in_sources": "ok"}
    assert stages(sink) == ["retrieve", "context", "llm", "validate"]
    assert sink.traces[-1]["result"]["status"] == "answered"
    assert "Таймаут соединения составляет 30 секунд." in llm.calls[0][1].content  # источник ушёл в промпт


def test_refusal_from_llm() -> None:
    answerer, sink, _ = make([json.dumps({"answerable": False, "missing": "сведений о ЧМ"})])
    answer = answerer.ask("Кто выиграл ЧМ-2018?")
    assert (answer.status, answer.refusal_reason) == ("refused", "not_in_sources")
    assert answer.hits  # найденное показывается и при отказе


def test_refusal_without_hits_skips_llm() -> None:
    answerer, sink, llm = make([GOOD], hits=[])
    answer = answerer.ask("что угодно")
    assert (answer.status, answer.refusal_reason) == ("refused", "no_relevant_context")
    assert llm.calls == []


def test_bad_json_is_repaired_once() -> None:
    answerer, sink, llm = make(["<think>думаю</think> это не json", GOOD])
    assert answerer.ask("Какой таймаут?").status == "answered"
    assert len(llm.calls) == 2
    assert sink.traces[-1]["stages"][2]["attempts"] == 2


def test_bad_json_twice_is_error() -> None:
    answerer, sink, _ = make(["мусор", "снова мусор"])
    answer = answerer.ask("Какой таймаут?")
    assert (answer.status, answer.refusal_reason) == ("error", "llm_bad_output")
    assert answer.hits


def test_llm_unavailable_degrades() -> None:
    answerer, sink, _ = make([LLMUnavailable("connection refused")])
    answer = answerer.ask("Какой таймаут?")
    assert answer.status == "degraded" and answer.hits
    assert answer.llm_error is not None  # причина и подсказка — для чата
    assert (answer.llm_error.kind, answer.llm_error.reason) == ("connect", "connection refused")
    assert "llm.base_url" in answer.llm_error.hint
    assert stages(sink) == ["retrieve", "context", "llm"]
    assert sink.traces[-1]["stages"][2]["status"] == "error"


def test_invalid_citation_is_reported() -> None:
    bad = json.dumps({"answerable": True, "answer": "Таймаут 30 секунд [7].", "citations": []})
    answer = make([bad])[0].ask("Какой таймаут?")
    assert answer.status == "answered"
    assert answer.checks["citations_exist"].startswith("fail")


OTHER = CHUNK.model_copy(update={"chunk_id": "reg:c0002", "seq": 2, "text": "Повторных попыток соединения — три."})


def _cited(n_timeout: int, n_retries: int) -> str:
    """Ответ модели: таймаут сослан на [n_timeout], попытки — на [n_retries]."""
    return json.dumps(
        {"answerable": True, "answer": f"Таймаут 30 секунд [{n_timeout}], попыток три [{n_retries}].",
         "citations": [{"source": n_timeout, "quote": "Таймаут соединения составляет 30 секунд"},
                       {"source": n_retries, "quote": "Повторных попыток соединения — три"}]},
        ensure_ascii=False,
    )  # fmt: skip


def test_swapped_citation_numbers_are_fixed_by_retry() -> None:
    """Модель перепутала номера источников: одна повторная попытка с указанием, где какая цитата."""
    answerer, sink, llm = make([_cited(2, 1), _cited(1, 2)], hits=[CHUNK, OTHER])
    answer = answerer.ask("Какой таймаут и сколько попыток?")
    assert len(llm.calls) == 2
    assert "из источника [1], а указана как [2]" in llm.calls[1][-1].content
    assert [(c.n, c.chunk_id) for c in answer.citations] == [(1, "reg:c0001"), (2, "reg:c0002")]
    assert answer.checks["quotes_in_sources"] == "ok"
    llm_stage = sink.traces[-1]["stages"][2]
    assert llm_stage["attempts"] == 2 and llm_stage["citation_repair"] == [[2, 1], [1, 2]]


def test_swapped_citation_numbers_reported_when_retry_fails() -> None:
    answerer, _, llm = make([_cited(2, 1), _cited(2, 1)], hits=[CHUNK, OTHER])
    answer = answerer.ask("Какой таймаут и сколько попыток?")
    assert len(llm.calls) == 2  # повторная попытка одна
    assert answer.checks["quotes_in_sources"] == "fail: цитата из [1] указана как [2]; цитата из [2] указана как [1]"


def test_paraphrase_is_not_a_wrong_number() -> None:
    """Цитаты нет ни в одном источнике (пересказ) — номер по ней не проверить, повторной попытки нет."""
    cite = [{"source": 1, "quote": "ждать соединения полминуты"}]
    para = json.dumps({"answerable": True, "answer": "Ждать полминуты [1].", "citations": cite}, ensure_ascii=False)
    answerer, _, llm = make([para])
    assert answerer.ask("Какой таймаут?").checks["quotes_in_sources"] == "ok" and len(llm.calls) == 1


def test_payloads_hashed_when_disabled() -> None:
    answerer, sink, _ = make([GOOD], log_payloads=False)
    answerer.ask("секретный вопрос")
    dumped = json.dumps(sink.traces[-1], ensure_ascii=False)
    assert "секретный вопрос" not in dumped and "text_sha1" in dumped


# ---------- HTTP-клиент LLM ----------

MSG = [Message("user", "привет")]
OK = {"model": "m", "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}], "usage": {}}


@respx.mock
def test_client_retries_on_503() -> None:
    route = respx.post("http://llm/v1/chat/completions").mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json=OK)]
    )
    client = OpenAICompatibleClient("http://llm/v1", "m", retries=2)
    assert client.complete(MSG, GenParams()).text == "{}"
    assert route.call_count == 2
    assert json.loads(route.calls[0].request.content)["response_format"] == {"type": "json_object"}


@respx.mock
def test_client_reasoning_effort() -> None:
    """Thinking-модели без reasoning_effort=none тратят max_tokens на рассуждение; None — поле не передаётся."""
    route = respx.post("http://llm/v1/chat/completions").mock(return_value=httpx.Response(200, json=OK))
    OpenAICompatibleClient("http://llm/v1", "m", reasoning_effort="none").complete(MSG, GenParams())
    OpenAICompatibleClient("http://llm/v1", "m").complete(MSG, GenParams())
    sent = [json.loads(c.request.content) for c in route.calls]
    assert sent[0]["reasoning_effort"] == "none" and "reasoning_effort" not in sent[1]
    assert "thinking" not in sent[0] and "thinking" not in sent[1]


@respx.mock
def test_client_thinking_disabled() -> None:
    """GLM (z.ai) не учитывает reasoning_effort: рассуждение выключает поле thinking. Те же поля — у LangChain."""
    from inverum.core.config import LLMConfig
    from inverum.pipeline.factory import reasoning_fields

    route = respx.post("http://llm/v1/chat/completions").mock(return_value=httpx.Response(200, json=OK))
    OpenAICompatibleClient("http://llm/v1", "m", thinking="disabled").complete(MSG, GenParams())
    assert json.loads(route.calls[0].request.content)["thinking"] == {"type": "disabled"}
    cfg = LLMConfig(thinking="disabled")
    assert reasoning_fields(cfg) == {"reasoning_effort": "none", "thinking": {"type": "disabled"}}
    assert reasoning_fields(LLMConfig(reasoning_effort=None)) == {}


@respx.mock
def test_client_json_schema_with_fallback() -> None:
    """Схема уходит как response_format=json_schema; сервер её не знает (400) — повтор с json_object."""
    route = respx.post("http://llm/v1/chat/completions").mock(
        side_effect=[httpx.Response(200, json=OK), httpx.Response(400, text="unknown"), httpx.Response(200, json=OK)]
    )
    client = OpenAICompatibleClient("http://llm/v1", "m")
    params = GenParams(json_schema={"type": "object"})
    client.complete(MSG, params)
    client.complete(MSG, params)
    formats = [json.loads(c.request.content)["response_format"] for c in route.calls]
    assert formats[0]["json_schema"]["schema"] == {"type": "object"} and formats[1]["type"] == "json_schema"
    assert formats[2] == {"type": "json_object"}


def test_client_rejects_non_ascii_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Заглушка вроде «<ключ>» вместо ключа — понятная ошибка без значения ключа, а не UnicodeEncodeError."""
    monkeypatch.setenv("TEST_LLM_KEY", "<ключ>")
    with pytest.raises(ConfigError, match="TEST_LLM_KEY") as e:
        OpenAICompatibleClient("http://llm/v1", "m", api_key_env="TEST_LLM_KEY")
    assert "ключ>" not in str(e.value)


@respx.mock
def test_client_no_retry_on_400() -> None:
    route = respx.post("http://llm/v1/chat/completions").mock(return_value=httpx.Response(400, text="bad"))
    with pytest.raises(LLMBadRequest):
        OpenAICompatibleClient("http://llm/v1", "m", retries=2).complete(MSG, GenParams())
    assert route.call_count == 1


@respx.mock
def test_client_timeout_is_unavailable() -> None:
    route = respx.post("http://llm/v1/chat/completions").mock(side_effect=httpx.ReadTimeout("timeout"))
    with pytest.raises(LLMUnavailable):
        OpenAICompatibleClient("http://llm/v1", "m", retries=1).complete(MSG, GenParams())
    assert route.call_count == 2


@respx.mock
def test_client_pauses_grow_and_follow_retry_after() -> None:
    """Пауза перед повтором удваивается от retry_delay_s; Retry-After провайдера при 429 важнее, но не дольше
    retry_max_delay_s."""
    url = "http://llm/v1/chat/completions"
    pauses: list[float] = []
    client = OpenAICompatibleClient("http://llm/v1", "m", retries=3, retry_delay_s=0.5, retry_max_delay_s=1.5,
                                    sleep=pauses.append)  # fmt: skip
    respx.post(url).mock(side_effect=[httpx.Response(503)] * 3 + [httpx.Response(200, json=OK)])
    client.complete(MSG, GenParams())
    assert pauses == [0.5, 1.0, 1.5]  # 0,5 -> 1 -> 2, но потолок 1,5

    pauses.clear()
    respx.post(url).mock(side_effect=[httpx.Response(429, headers={"Retry-After": "1"}),
                                      httpx.Response(429, headers={"Retry-After": "120"}),
                                      httpx.Response(200, json=OK)])  # fmt: skip
    client.complete(MSG, GenParams())
    assert pauses == [1.0, 1.5]  # как просит провайдер; 120 с — не дольше потолка


@respx.mock
def test_client_error_kinds_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Вид сбоя определяет подсказку пользователю; ключ API в причину не попадает, даже если провайдер его вернул."""
    monkeypatch.setenv("TEST_LLM_KEY", "sk-secret-123")
    url = "http://llm/v1/chat/completions"

    def fail(response: httpx.Response | Exception, retries: int = 0) -> LLMBadRequest | LLMUnavailable:
        respx.post(url).mock(side_effect=[response] * (retries + 1))
        client = OpenAICompatibleClient("http://llm/v1", "m", api_key_env="TEST_LLM_KEY", retries=retries,
                                        sleep=lambda s: None)  # fmt: skip
        with pytest.raises((LLMBadRequest, LLMUnavailable)) as e:
            client.complete(MSG, GenParams(json_mode=False))
        return e.value

    auth = fail(httpx.Response(401, text="Invalid key sk-secret-123 (Authorization: Bearer sk-secret-123)"))
    assert isinstance(auth, LLMBadRequest) and auth.kind == "auth" and "LLM_API_KEY" in auth.hint
    assert "sk-secret-123" not in str(auth) and str(auth).startswith("HTTP 401: Invalid key ***")
    assert fail(httpx.Response(404, text="model not found")).kind == "not_found"
    assert fail(httpx.Response(429), retries=1).kind == "rate_limit"
    assert fail(httpx.Response(502), retries=1).kind == "server"
    assert fail(httpx.ConnectError("refused")).kind == "connect"
    assert fail(httpx.ConnectTimeout("slow connect")).kind == "connect"
    assert fail(httpx.ReadTimeout("slow model")).kind == "timeout"
