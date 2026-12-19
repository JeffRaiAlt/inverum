"""Решение о внешних инструментах через LangChain (по умолчанию). Модель — подделка с заданными tool_calls,
сети нет. Проверяется то, что отличает режим: кто решает и что защита не пропускает наружу лишнего."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from test_external import FOUND, PROMPTS, Source
from test_rerank import Base, WordOverlap
from test_tools import QUESTION as CBR_QUESTION
from test_tools import TODAY, cbr

from inverum.answer.answerer import Answerer
from inverum.answer.context import ContextBuilder
from inverum.answer.langchain_planner import LangChainPlanner
from inverum.answer.planner import ExternalServices, Planner
from inverum.answer.prompts import PromptTemplate
from inverum.answer.validators import VALIDATORS
from inverum.core.config import AppConfig
from inverum.core.observability import MemoryTraceSink
from inverum.external.terms import TermExtractor
from inverum.external.tool_args import GROUNDING
from inverum.index.retrievers import RerankingRetriever
from inverum.llm.fake import FakeLLMClient
from inverum.pipeline import factory

Call = tuple[str, dict[str, Any]]


class FakeChat:
    """Чат-модель LangChain для тестов: на каждый вызов — заданный список tool_calls или исключение."""

    def __init__(self, *replies: list[Call] | Exception) -> None:
        self.replies = list(replies)
        self.tools: list[dict[str, Any]] = []
        self.prompts: list[Any] = []

    def bind_tools(self, tools: list[dict[str, Any]]) -> FakeChat:
        self.tools = tools
        return self

    def invoke(self, messages: Any) -> AIMessage:
        self.prompts.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        calls = [{"name": name, "args": args, "id": f"c{i}"} for i, (name, args) in enumerate(reply)]
        return AIMessage(content="", tool_calls=calls)


def planner(tool: Any, chat: FakeChat) -> tuple[LangChainPlanner, MemoryTraceSink, MemoryTraceSink]:
    reply = {"answerable": True, "answer": "Ответ [4].", "citations": [{"source": 4, "quote": None}]}
    answerer = Answerer(FakeLLMClient([json.dumps(reply)] * 2), PromptTemplate(PROMPTS / "v1"), ContextBuilder(),
                        VALIDATORS, PromptTemplate(PROMPTS / "v2"))  # fmt: skip
    audit, sink = MemoryTraceSink(), MemoryTraceSink()
    external = ExternalServices([tool], WordOverlap(), audit, min_score=0.1)  # type: ignore[list-item,arg-type]
    retriever = RerankingRetriever(Base(), WordOverlap(), candidates=3)  # type: ignore[arg-type]
    cfg = AppConfig.model_validate({"source": {"root": "."}})
    routes = {tool.name: factory.ROUTES[tool.name](tool, cfg)}  # описание инструмента — как в сервисе
    p = LangChainPlanner(retriever, answerer, sink, external, min_score=0.1, chat=chat, routes=routes,
                         today=lambda: TODAY)  # fmt: skip
    return p, audit, sink


def plan_stage(sink: MemoryTraceSink) -> dict[str, Any]:
    return next(s for s in sink.traces[-1]["stages"] if s["stage"] == "plan")


def test_model_decides_and_only_question_words_leave() -> None:
    """Модель вызвала Википедию с двумя запросами; «протокол передачи» в вопросе нет — уходит только TCP."""
    source = Source(FOUND)
    chat = FakeChat([("wikipedia", {"queries": ["TCP", "протокол передачи"]})])
    p, audit, sink = planner(source, chat)
    answer = p.ask("что такое TCP", mode="local_plus_external")
    assert source.calls == [["TCP"]] and audit.traces[0]["sent"] == {"queries": ["TCP"]}
    assert answer.external is not None and answer.external.status == "ok"
    assert [t["function"]["name"] for t in chat.tools] == ["wikipedia"]  # схема инструмента передана модели
    stage = plan_stage(sink)
    assert stage["by"] == "langchain" and stage["calls"][0]["tool"] == "wikipedia"
    assert "что такое TCP" in str(chat.prompts[0])  # промпт ChatPromptTemplate с вопросом


def test_model_additions_are_trimmed() -> None:
    """Модель дописала в запрос дату из своей памяти — дата вырезана, остальное из вопроса уходит."""
    source = Source(FOUND)
    question = "Регламент ссылается на Федеральный закон № 152-ФЗ «О персональных данных». Когда он принят?"
    chat = FakeChat([("wikipedia", {"queries": ["Федеральный закон от 27.07.2006 № 152-ФЗ «О персональных данных»"]})])
    p, audit, _ = planner(source, chat)
    p.ask(question, mode="local_plus_external")
    assert source.calls == [["Федеральный закон № 152-ФЗ «О персональных данных»"]]
    assert audit.traces[0]["sent"] == {"queries": source.calls[0]}


@pytest.mark.parametrize(
    ("question", "queries", "detail"),
    [
        ("Сколько дней длится отпуск?", ["трудовой кодекс"], GROUNDING),  # слов нет в вопросе
        ("Как настроить Zeus?", ["Zeus"], GROUNDING),  # слово из denylist вырезано до проверки
        ("Что такое TCP?", [], "модель не дала запросов"),
    ],
)
def test_ungrounded_queries_never_leave(question: str, queries: list[str], detail: str) -> None:
    source = Source(FOUND)
    source.extractor = TermExtractor(denylist=["zeus"])
    p, audit, _ = planner(source, FakeChat([("wikipedia", {"queries": queries})]))
    answer = p.ask(question, mode="local_plus_external")
    assert source.calls == [] and audit.traces == []
    assert answer.external is not None and answer.external.status == "disabled"
    assert (answer.external.detail or "").startswith(detail)


@pytest.mark.parametrize(
    ("reply", "detail"),
    [([], "модель не вызвала инструмент"), (RuntimeError("нет связи"), "модель не ответила: RuntimeError")],
)
def test_no_call_or_failed_model_keeps_local_answer(reply: list[Call] | Exception, detail: str) -> None:
    source = Source(FOUND)
    p, _, _ = planner(source, FakeChat(reply))
    answer = p.ask("что такое TCP", mode="local_plus_external")
    assert source.calls == [] and answer.status != "error"
    assert answer.external is not None and (answer.external.status, answer.external.detail) == ("disabled", detail)


def test_cbr_rate_from_model_quotes() -> None:
    """Модель дала «юань» вместо «юаней» — вариант из списка засчитан; наружу уходит только дата."""
    tool = cbr()
    chat = FakeChat([("cbr_rate", {"date": "10.12.2026", "currency": "юань", "amount": "2 000"})])
    p, audit, _ = planner(tool, chat)
    answer = p.ask(CBR_QUESTION, mode="local_plus_external")
    assert audit.traces[0]["sent"] == {"date_req": "10/12/2026"}
    assert answer.external is not None and answer.external.tools[0].args == {
        "date": "2026-12-10", "currency": "CNY", "amount": "2000"}  # fmt: skip


def test_cbr_rate_invented_date_is_rejected() -> None:
    tool = cbr()
    chat = FakeChat([("cbr_rate", {"date": "11.12.2026", "currency": "юань"})])
    p, audit, _ = planner(tool, chat)
    answer = p.ask(CBR_QUESTION, mode="local_plus_external")
    assert audit.traces == [] and answer.external is not None
    assert (answer.external.detail or "").startswith(GROUNDING)


def test_factory_switch() -> None:
    """LangChain — по умолчанию; native — одной настройкой; без внешних инструментов — обычный планировщик."""
    parts = {"retriever": Base(), "answerer": None, "trace_sink": MemoryTraceSink()}
    external = ExternalServices([Source(FOUND)], None, MemoryTraceSink())  # type: ignore[list-item]
    on = AppConfig.model_validate({"source": {"root": "."}, "external": {"tools": ["wikipedia"],
                                                                        "orchestrator": "langchain"}})  # fmt: skip
    assert type(factory.make_planner(on, external=external, **parts)) is LangChainPlanner
    assert type(factory.make_planner(on, external=None, **parts)) is Planner
    off = AppConfig.model_validate({"source": {"root": "."}, "external": {"tools": ["wikipedia"],
                                                                         "orchestrator": "native"}})  # fmt: skip
    default = AppConfig.model_validate({"source": {"root": "."}, "external": {"tools": ["wikipedia"]}})
    assert type(factory.make_planner(default, external=external, **parts)) is LangChainPlanner
    assert type(factory.make_planner(off, external=external, **parts)) is Planner
