"""Аргументы инструментов через LLM с проверкой привязки и курс ЦБ. Сети в тестах нет:
LLM поддельная, ЦБ отвечает сохранёнными ответами (tests/fixtures/cbr, сняты 2026-12-15)."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from test_rerank import Base, WordOverlap

from inverum.answer.answerer import Answerer
from inverum.answer.context import ContextBuilder
from inverum.answer.planner import ExternalServices, Planner
from inverum.answer.prompts import PromptTemplate
from inverum.answer.validators import VALIDATORS
from inverum.core.config import AppConfig
from inverum.core.models import Chunk, ScoredChunk
from inverum.core.observability import MemoryTraceSink
from inverum.external.cbr_rate import CbrRateTool, money
from inverum.external.cbr_rate import spec as cbr_spec
from inverum.external.tool_args import (
    GROUNDING,
    ArgField,
    LLMArgsExtractor,
    ToolSpec,
    parse_amount,
    parse_choice,
    parse_date,
)
from inverum.index.retrievers import RerankingRetriever
from inverum.llm.fake import FakeLLMClient
from inverum.pipeline.contract import ask_view

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures" / "cbr"
TODAY = date(2026, 12, 15)
CURRENCIES = {"USD": ["доллар", "долларов", "доллара"], "CNY": ["юань", "юаней", "юаня"], "AMD": ["драмов"]}
QUESTION = "В командировке 10.12.2026 я оплатил гостиницу — 2 000 юаней. Сколько мне возместят в рублях?"


# ---------- разбор значений ----------


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        ("10.12.2026", date(2026, 12, 10)),
        ("2026-12-10", date(2026, 12, 10)),
        ("10 декабря 2026 года", date(2026, 12, 10)),
        ("10 декабря", date(2026, 12, 10)),  # без года — текущий
        ("20 декабря", date(2025, 12, 20)),  # без года, но позже завтра — прошлый
        ("3 мая", date(2026, 5, 3)),
        ("вчера", date(2026, 12, 14)),
        ("31.02.2026", None),  # несуществующая дата
        ("с 10.12.2026 по 12.12.2026", None),  # две даты — неоднозначно
        ("в прошлый вторник", None),  # не разбирается — не угадываем
    ],
)
def test_parse_date(quote: str, expected: date | None) -> None:
    assert parse_date(quote, TODAY) == expected


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        ("2 000 юаней", Decimal(2000)),
        ("2\u00a0000 юаней", Decimal(2000)),  # неразрывный пробел: Word, сайты
        ("1\u202f250\u202f000,5", Decimal("1250000.5")),  # узкий неразрывный: Excel, macOS
        ("2000,50", Decimal("2000.50")),
        ("1,5 тыс. долларов", Decimal(1500)),
        ("10.12.2026", None),  # дата — не сумма
        ("от 2 до 3 тысяч", None),
        ("две тысячи", None),
    ],
)
def test_parse_amount(quote: str, expected: Decimal | None) -> None:
    assert parse_amount(quote) == expected


@pytest.mark.parametrize(
    ("quote", "expected"),
    [("юаней", "CNY"), ("CNY", "CNY"), ("100 долларов", "USD"), ("долларов и юаней", None), ("тенге", None)],
)
def test_parse_choice(quote: str, expected: str | None) -> None:
    assert parse_choice(quote, CURRENCIES) == expected


# ---------- извлечение и проверка привязки ----------

SPEC = ToolSpec(
    "t",
    "тест",
    (
        ArgField("date", "date", "дата"),
        ArgField("currency", "choice", "валюта", choices=CURRENCIES),
        ArgField("amount", "amount", "сумма", required=False),
    ),
)


def reply(needed: bool = True, **quotes: str | tuple[str, int] | None) -> str:
    fields = {}
    for name in ("date", "currency", "amount"):
        q = quotes.get(name)
        quote, fragment = q if isinstance(q, tuple) else (q, None)
        fields[name] = {"quote": quote, "fragment": fragment}
    return json.dumps({"needed": needed, "fields": fields}, ensure_ascii=False)


def extractor(*replies: str | Exception, spec: ToolSpec = SPEC) -> tuple[LLMArgsExtractor, FakeLLMClient]:
    llm = FakeLLMClient(list(replies))
    return LLMArgsExtractor(llm, PromptTemplate(ROOT / "prompts" / "tools" / "v1"), spec, today=lambda: TODAY), llm


def local_hit(text: str) -> ScoredChunk:
    chunk = Chunk(chunk_id="d:c0", doc_id="d", seq=0, text=text, context="", content_hash="h", meta={"citation": "Р"})
    return ScoredChunk(chunk=chunk, score=1.0, rank=1, retriever="r")


def test_extract_grounded_values_and_schema_sent() -> None:
    ex, llm = extractor(reply(date="10.12.2026", currency="юаней", amount="2 000 юаней"))
    found = ex.extract(QUESTION, [])
    assert found.values == {"date": date(2026, 12, 10), "currency": "CNY", "amount": Decimal(2000)}
    prompt = llm.calls[0]
    assert "Сегодня 15.12.2026" in prompt[0].content and QUESTION in prompt[1].content


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (reply(date="11.12.2026", currency="юаней"), f"{GROUNDING}: цитата «11.12.2026» не найдена в вопросе"),
        (reply(date="10.12.2026", currency="юаней", amount="две тысячи"), f"{GROUNDING}: цитата «две тысячи»"),
        (reply(date="10.12.2026", currency="гостиницу"), f"{GROUNDING}: из «гостиницу» не получить"),
        (reply(currency="юаней"), "в вопросе нет значения «date»"),
        (reply(False, date="10.12.2026", currency="юаней"), "по вопросу инструмент не нужен"),
        ("не JSON", "аргументы не получены"),
        (RuntimeError("LLM упала"), "аргументы не получены"),
    ],
)
def test_extract_refuses_with_reason(answer: str | Exception, reason: str) -> None:
    found = extractor(answer)[0].extract(QUESTION, [])
    assert found.values is None and found.detail is not None and found.detail.startswith(reason)


def test_extract_value_from_fragment() -> None:
    hits = [local_hit("Лимит возмещения — 300 долларов в сутки.")]
    ex, _ = extractor(reply(date="10.12.2026", currency=("долларов", 1), amount=("300 долларов", 1)))
    found = ex.extract("Сколько это в рублях на 10.12.2026?", hits)
    assert found.values == {"date": date(2026, 12, 10), "currency": "USD", "amount": Decimal(300)}
    wrong = extractor(reply(date="10.12.2026", currency=("долларов", 2)))[0].extract("на 10.12.2026?", hits)
    assert wrong.detail == f"{GROUNDING}: цитата «долларов» не найдена во фрагменте 2"


# ---------- курс ЦБ ----------


def cbr_transport(calls: list[str] | None = None, status: int = 200) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        day, month, year = request.url.params["date_req"].split("/")
        if calls is not None:
            calls.append(request.url.params["date_req"])
        if status != 200:
            return httpx.Response(status)
        path = FIXTURES / f"{year}-{month}-{day}.xml"
        return httpx.Response(200, content=path.read_bytes()) if path.exists() else httpx.Response(200, content=b"<x")

    return httpx.MockTransport(handle)


def cbr(*replies: str, transport: httpx.BaseTransport | None = None) -> CbrRateTool:
    ex = extractor(*(replies or (reply(),)), spec=cbr_spec(CURRENCIES))[0]
    return CbrRateTool(ex, today=lambda: TODAY, transport=transport or cbr_transport())


def test_conversion_sends_only_the_date() -> None:
    tool = cbr(reply(date="10.12.2026", currency="юаней", amount="2 000 юаней"))
    plan = tool.plan(QUESTION, [])
    assert plan.args == {"date": "2026-12-10", "currency": "CNY", "amount": "2000"}
    assert plan.sent == {"date_req": "10/12/2026"}  # валюта и сумма остаются у нас
    chunk = tool.call(plan.args).chunks[0]
    assert "1 CNY (Юань) = 12,3507 руб." in chunk.text and "2 000 CNY × 12,3507 = 24 701,40 руб." in chunk.text
    assert chunk.origin == "external" and chunk.meta["value"] == "24 701,40"


def test_weekend_uses_last_set_rate() -> None:
    chunk = cbr().rate(date(2026, 12, 13), "USD").chunks[0]
    assert "на 13.12.2026 (установлен на 12.12.2026): 1 USD (Доллар США) = 82,7937 руб." in chunk.text


def test_future_date_is_not_a_rate() -> None:
    """ЦБ на 20.12 молча отдаёт курс 16.12 — это «ещё не установлен», а не ответ."""
    tool = cbr(reply(date="20.12.2026", currency="юаня"))
    assert tool.plan("Курс юаня на 20.12.2026?", []).detail == "курс на 20.12.2026 ещё не установлен"
    result = tool.rate(date(2026, 12, 20), "CNY")
    assert (result.status, result.detail) == ("unavailable", "курс на 20.12.2026 ещё не установлен")


def test_rate_per_unit_for_nominal_100() -> None:
    chunk = cbr().rate(date(2026, 12, 10), "AMD", Decimal(1000)).chunks[0]
    assert "1 000 AMD × 0,2307 = 230,69 руб." in chunk.text  # VunitRate 0,230688, а не Value за 100


@pytest.mark.parametrize(
    ("transport", "status"),
    [
        (cbr_transport(status=503), "unavailable"),
        (cbr_transport(status=404), "error"),
        (httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("t"))), "timeout"),
        (httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("c"))), "unavailable"),
    ],
)
def test_cbr_failures_are_statuses(transport: httpx.BaseTransport, status: str) -> None:
    assert cbr(transport=transport).rate(date(2026, 12, 10), "USD").status == status


def test_bad_xml_and_unknown_currency() -> None:
    assert cbr().rate(date(2026, 12, 9), "USD").status == "error"  # фикстуры нет — битый XML
    result = cbr().rate(date(2026, 12, 10), "XYZ")
    assert (result.status, result.detail) == ("error", "в таблице ЦБ нет валюты XYZ")


def test_past_rates_are_cached() -> None:
    calls: list[str] = []
    tool = cbr(transport=cbr_transport(calls))
    tool.rate(date(2026, 12, 10), "USD")
    tool.rate(date(2026, 12, 10), "CNY")
    assert calls == ["10/12/2026"]


def test_money_format() -> None:
    assert (money(Decimal("24701.4"), 2), money(Decimal(2000)), money(Decimal("12.3507"), 4)) == (
        "24 701,40",
        "2 000",
        "12,3507",
    )


# ---------- в планировщике ----------


def test_planner_answers_with_rate() -> None:
    answer_reply = {"answerable": True, "answer": "24 701,40 руб. [1][4]", "citations": [{"source": 4, "quote": None}]}
    llm = FakeLLMClient([json.dumps(answer_reply)])
    answerer = Answerer(
        llm,
        PromptTemplate(ROOT / "prompts" / "answer" / "v1"),
        ContextBuilder(),
        VALIDATORS,
        PromptTemplate(ROOT / "prompts" / "answer" / "v2"),
    )
    tool = cbr(reply(date="10.12.2026", currency="юаней", amount="2 000 юаней"))
    audit = MemoryTraceSink()
    external = ExternalServices([tool], WordOverlap(), audit)  # type: ignore[list-item,arg-type]
    retriever = RerankingRetriever(Base(), WordOverlap(), candidates=3)  # type: ignore[arg-type]
    planner = Planner(retriever, answerer, MemoryTraceSink(), external, min_score=0.1)
    answer = planner.ask(QUESTION, mode="local_plus_external")

    assert answer.status == "answered" and answer.hits[-1].chunk.chunk_id == "cbr:2026-12-10:CNY"
    assert answer.external is not None and answer.external.tools[0].args == tool.plan(QUESTION, []).args
    assert audit.traces[0]["sent"] == {"date_req": "10/12/2026"}
    assert "Официальный курс ЦБ РФ" in llm.calls[0][-1].content
    cfg = AppConfig.model_validate({"source": {"root": "."}, "external": {"tools": ["wikipedia"]}})
    ext = ask_view(answer, cfg, "local_plus_external")["external_source"]
    assert (ext["used"], ext["status"], ext["tools"][0]["name"]) == (True, "ok", "cbr_rate")


def test_tool_refusal_keeps_local_answer() -> None:
    no = cbr(reply(False))
    plan = no.plan(QUESTION, [])
    assert plan.args is None and plan.detail == "по вопросу инструмент не нужен"


def test_tool_metrics() -> None:
    from inverum.pipeline.contract_eval import tool_metrics

    rows = [
        {
            "expected_tools": ["cbr_rate"],
            "called_tools": ["cbr_rate"],
            "grounding_rejected": [],
            "value_in_answer": True,
        },
        {"expected_tools": [], "called_tools": ["cbr_rate"], "grounding_rejected": []},
        {"expected_tools": ["cbr_rate"], "called_tools": [], "grounding_rejected": ["cbr_rate"]},
    ]
    assert tool_metrics(rows) == {
        "questions": 3,
        "selection_precision": 0.5,
        "selection_recall": 0.5,
        "selection_exact": round(1 / 3, 4),
        "grounding_rejected": 1,
        "value_in_answer": 1.0,
    }
