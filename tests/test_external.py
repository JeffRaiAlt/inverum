"""Внешний источник: что уходит наружу, адаптер Википедии, планировщик. Сети в тестах нет."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest
from test_rerank import Base, Broken, WordOverlap

from inverum.answer.answerer import Answerer
from inverum.answer.context import ContextBuilder
from inverum.answer.planner import ExternalServices, Planner
from inverum.answer.prompts import PromptTemplate
from inverum.answer.validators import VALIDATORS
from inverum.chunking.structural import StructuralChunker
from inverum.core.config import AppConfig
from inverum.core.interfaces import ExternalResult
from inverum.core.models import Chunk
from inverum.core.observability import MemoryTraceSink
from inverum.external.infobox import parse_infobox
from inverum.external.terms import TermExtractor
from inverum.external.wikipedia import WikipediaTool
from inverum.index.embedders import HashEmbedder
from inverum.index.retrievers import RerankingRetriever
from inverum.llm.fake import FakeLLMClient
from inverum.pipeline.contract import ask_view

PROMPTS = Path(__file__).parents[1] / "prompts" / "answer"

# ---------- что уходит наружу ----------


@pytest.mark.parametrize(
    ("question", "sent"),
    [
        ("В инструкции PhonerLite указан TCP. Как расшифровывается TCP и чем он отличается от UDP?", ["TCP", "UDP"]),
        ("Используется OpenVPN. Что представляет собой технология OpenVPN и какая у неё лицензия?", ["OpenVPN"]),
        (
            "Регламент по ПДн ссылается на Федеральный закон № 152-ФЗ «О персональных данных». Когда он принят?",
            ["152-ФЗ О персональных данных"],
        ),
        ("Что такое СБП?", ["СБП"]),
        ("Что такое дебиторская задолженность?", ["дебиторская задолженность"]),
        ("Чем Microsoft Teams отличается от Zoom?", ["Microsoft Teams", "Zoom"]),
        ("Сколько дней длится отпуск?", []),
    ],
)
def test_only_terms_are_sent(question: str, sent: list[str]) -> None:
    assert TermExtractor().extract(question, []) == sent


@pytest.mark.parametrize(
    "question",
    [
        "Какой лимит у клиента Иванова И.И. по договору 4521?",
        "Почему И. И. Иванов не отвечает по +7 (999) 123-45-67?",
        "Кто такой Иванов?",
        "Кому писать: ivanov@corp.example или на portal.corp.example?",
        "Что сказано в A-HR-001 и где стоит SRV-DB-01?",
        "Какие льготы даёт ООО «Ромашка»?",
        "Как настроить Zeus?",
        "КАКОЙ ЛИМИТ У ИВАНОВА?",
    ],
)
def test_sensitive_data_is_not_sent(question: str) -> None:
    assert TermExtractor(denylist=["zeus"]).extract(question, []) == []


# ---------- Википедия ----------

ARTICLE = "TCP — протокол передачи данных.\n\n== Отличия ==\nTCP устанавливает соединение.\n\n== Ссылки ==\nrfc"


def page(pageid: int, title: str, **extra: object) -> dict:
    revisions = [{"revid": 77, "timestamp": "2026-11-20T10:00:00Z"}]
    return {"pageid": pageid, "title": title, "extract": ARTICLE, "revisions": revisions, **extra}


def wikipedia(handler: Callable[[httpx.Request], httpx.Response], **kwargs: object) -> WikipediaTool:
    chunker = StructuralChunker(HashEmbedder(dim=8).token_counter(), max_tokens=60, min_tokens=1)
    transport = httpx.MockTransport(handler)
    return WikipediaTool(TermExtractor(), chunker, transport=transport, **kwargs)  # type: ignore[arg-type]


def test_wikipedia_article_becomes_chunks_with_revision_link() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "owner.example" in request.headers["user-agent"]
        return httpx.Response(200, json={"query": {"pages": [page(1, "TCP")]}})

    result = wikipedia(handler, contact="https://owner.example").call({"queries": ["TCP"]})
    assert result.status == "ok" and {c.origin for c in result.chunks} == {"external"}
    assert [c.section_path for c in result.chunks] == [[], ["Отличия"]]  # раздел «Ссылки» не нужен
    assert result.chunks[1].meta["source_path"] == "https://ru.wikipedia.org/w/index.php?oldid=77"
    assert result.chunks[1].meta["citation"] == "Википедия: TCP (ред. от 2026-11-20), Отличия"


def test_wikipedia_searches_when_title_is_ambiguous() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if params.get("list") == "search":
            return httpx.Response(200, json={"query": {"search": [{"title": "Нужная"}]}})
        found = page(2, "Нужная") if params["titles"] == "Нужная" else page(1, "X", pageprops={"disambiguation": ""})
        return httpx.Response(200, json={"query": {"pages": [found]}})

    assert {c.doc_id for c in wikipedia(handler).call({"queries": ["X"]}).chunks} == {"wikipedia:2"}


def test_wikipedia_answer_without_query_is_not_found() -> None:
    """Ответ без ключа query (CU-10: KeyError в прогоне 9b195622fd91) — «ничего не найдено», а не падение:
    после пустой страницы инструмент идёт в поиск, и найденная там статья всё равно попадает в ответ."""

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if params.get("list") == "search":
            return httpx.Response(200, json={"query": {"search": [{"title": "Электронная подпись"}]}})
        if params["titles"] == "Электронная подпись":
            return httpx.Response(200, json={"query": {"pages": [page(3, "Электронная подпись")]}})
        return httpx.Response(200, json={"batchcomplete": True})  # нет query

    result = wikipedia(handler).call({"queries": ["63-ФЗ"]})
    assert result.status == "ok" and {c.doc_id for c in result.chunks} == {"wikipedia:3"}
    empty = wikipedia(lambda r: httpx.Response(200, json={"batchcomplete": True})).call({"queries": ["63-ФЗ"]})
    assert (empty.status, empty.chunks, empty.detail) == ("ok", [], "статья не найдена")


def test_wikipedia_failure_is_a_status() -> None:
    def failing(error: Exception) -> Callable[[httpx.Request], httpx.Response]:
        def handler(request: httpx.Request) -> httpx.Response:
            raise error

        return handler

    cases = {
        "unavailable": [failing(httpx.ConnectError("нет связи")), lambda r: httpx.Response(503)],
        "timeout": [failing(httpx.ReadTimeout("долго"))],
        "error": [lambda r: httpx.Response(403), lambda r: httpx.Response(200, text="не json")],
    }
    for status, handlers in cases.items():
        for handler in handlers:
            result = wikipedia(handler).call({"queries": ["TCP"]})
            assert (result.status, result.chunks) == (status, [])
    # MediaWiki отвечает 200 и с ошибкой в теле: это сбой источника с причиной, а не KeyError
    limited = {"error": {"code": "ratelimited", "info": "You've exceeded your rate limit."}}
    result = wikipedia(lambda r: httpx.Response(200, json=limited)).call({"queries": ["TCP"]})
    assert (result.status, result.detail) == ("error", "MediaWiki: ratelimited: You've exceeded your rate limit.")
    forbidden = wikipedia(lambda r: httpx.Response(403), contact_env="USER_CONTACT").call({"queries": ["TCP"]})
    assert "USER_CONTACT" in str(forbidden.detail)  # подсказка называет переменную, которую надо задать


def test_contact_comes_from_env_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Контакт берётся из переменной, имя которой в external.wikipedia.contact_env; в конфиге значения нет."""
    from inverum.pipeline import factory

    cfg = AppConfig.model_validate({"source": {"root": "."}, "embedding": {"type": "hash"}})
    monkeypatch.setenv("USER_CONTACT", "owner.example")
    tool = factory.make_wikipedia(cfg, HashEmbedder(dim=8), None)
    assert tool.has_contact and "owner.example" in tool._http.headers["user-agent"]
    assert "owner.example" not in cfg.model_dump_json()
    monkeypatch.delenv("USER_CONTACT")
    assert not factory.make_wikipedia(cfg, HashEmbedder(dim=8), None).has_contact


CARD = """{{Не хватает источников|дата=2026-08-02}}
{{Нормативный акт
|название       = О персональных данных
|изображение    = Coat of Arms.svg
|принят         = [[Государственная дума РФ|Государственной думой]] [[8 июля]] [[2006 год]]а<ref>РГ</ref>
|подписан       = {{дата|27|07|2006|1}}
|вступил в силу = [[26 января]] [[2007 год]]а
|утратил силу   =
|редакция       = от {{nobr|[[2 июля]] [[2021 год]]а}}
}}
Текст статьи."""


def test_infobox_fields_are_plain_text() -> None:
    assert parse_infobox(CARD) == [
        ("название", "О персональных данных"),
        ("принят", "Государственной думой 8 июля 2006 года"),
        ("подписан", "27.07.2006"),
        ("вступил в силу", "26 января 2007 года"),
        ("редакция", "от 2 июля 2021 года"),
    ]
    assert parse_infobox("Статья без карточки {{nobr|x}}") == parse_infobox("{{Карточка|a=1|b=2") == []


def test_infobox_is_a_separate_fragment_after_lead() -> None:
    revision = {"revid": 77, "timestamp": "2026-11-20T10:00:00Z", "slots": {"main": {"content": CARD}}}
    found = page(1, "Закон", revisions=[revision])
    chunks = (
        wikipedia(lambda r: httpx.Response(200, json={"query": {"pages": [found]}})).call({"queries": ["Закон"]}).chunks
    )
    assert [c.section_path for c in chunks] == [[], ["Карточка статьи"], ["Отличия"]]
    assert "вступил в силу: 26 января 2007 года" in chunks[1].text


# ---------- планировщик ----------


class Source(WikipediaTool):
    """Настоящий plan (термины правилами), подменён только вызов API."""

    def __init__(self, result: ExternalResult | Exception) -> None:
        super().__init__(TermExtractor(), chunker=None)  # type: ignore[arg-type]
        self.result = result
        self.calls: list[list[str]] = []

    def call(self, args: Mapping[str, Any]) -> ExternalResult:
        self.calls.append(list(args["queries"]))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def wiki_chunk(n: int, text: str) -> Chunk:
    meta = {"source_path": "https://w/?oldid=1", "doc_title": "Википедия: TCP", "citation": "Википедия: TCP"}
    return Chunk(chunk_id=f"w:c{n}", doc_id="w", seq=n, text=text, context="", content_hash=f"w{n}", origin="external",
                 meta=meta)  # fmt: skip


FOUND = ExternalResult("ok", [wiki_chunk(0, "история"), wiki_chunk(1, "что такое tcp протокол")])
QUESTION = "что такое TCP"


def planner(source: Source, reranker: object = None, min_score: float = 0.1) -> tuple[Planner, FakeLLMClient]:
    reply = {"answerable": True, "answer": "Протокол [4].", "citations": [{"source": 4, "quote": None}]}
    llm = FakeLLMClient([json.dumps(reply)] * 2)
    answerer = Answerer(
        llm, PromptTemplate(PROMPTS / "v1"), ContextBuilder(), VALIDATORS, PromptTemplate(PROMPTS / "v2")
    )
    reranker = reranker or WordOverlap()
    external = ExternalServices([source], reranker, MemoryTraceSink(), min_score=0.1)  # type: ignore[arg-type]
    retriever = RerankingRetriever(Base(), reranker, candidates=3)  # type: ignore[arg-type]
    return Planner(retriever, answerer, MemoryTraceSink(), external, min_score=min_score), llm


def test_local_only_never_goes_outside() -> None:
    source = Source(FOUND)
    p, _ = planner(source)
    answer = p.ask(QUESTION)
    assert source.calls == [] and answer.external is None
    assert answer.refusal_reason == "low_relevance"  # в документах ответа нет


def test_external_fragments_follow_local_and_reach_contract() -> None:
    source = Source(FOUND)
    p, llm = planner(source)
    answer = p.ask(QUESTION, mode="local_plus_external")
    assert source.calls == [["TCP"]]
    assert [h.chunk.origin for h in answer.hits] == ["local"] * 3 + ["external"]  # «история» ниже порога
    assert [h.rank for h in answer.hits] == [1, 2, 3, 4]
    assert "внешняя справка: Википедия: TCP" in llm.calls[0][-1].content
    audit = p.external.audit.traces[0]  # type: ignore[union-attr,attr-defined]
    assert (audit["tool"], audit["sent"]) == ("wikipedia", {"queries": ["TCP"]})

    cfg = AppConfig.model_validate({"source": {"root": "."}, "external": {"tools": ["wikipedia"]}})
    view = ask_view(answer, cfg, "local_plus_external")
    ext = view["external_source"]
    assert (ext["used"], ext["status"]) == (True, "ok")
    assert ext["tools"] == [{"status": "ok", "used": True, "name": "wikipedia", "args": {"queries": ["TCP"]}}]
    assert view["sources"][0]["source_type"] == "external" and view["sources"][0]["url"] == "https://w/?oldid=1"


@pytest.mark.parametrize(
    ("result", "status"),
    [(ExternalResult("timeout"), "timeout"), (RuntimeError("ошибка в адаптере"), "error")],
)
def test_external_failure_keeps_local_result(result: ExternalResult | Exception, status: str) -> None:
    p, _ = planner(Source(result))
    local = p.ask(QUESTION)
    answer = p.ask(QUESTION, mode="local_plus_external")
    assert answer.external is not None and (answer.external.status, answer.external.used) == (status, False)
    assert (answer.status, answer.hits) == (local.status, local.hits)


def test_nothing_to_send_means_no_request() -> None:
    source = Source(FOUND)
    answer = planner(source)[0].ask("таймаут соединения", mode="local_plus_external")
    assert source.calls == [] and answer.external is not None and answer.external.status == "disabled"


def test_without_reranker_article_beginnings_are_used() -> None:
    answer = planner(Source(FOUND), Broken())[0].ask(QUESTION, mode="local_plus_external")
    assert [h.chunk.chunk_id for h in answer.hits][3:] == ["w:c0", "w:c1"]


def test_context_keeps_room_for_external() -> None:
    from inverum.core.models import ScoredChunk

    local = [c.model_copy(update={"text": "x" * 900, "origin": "local"}) for c in [wiki_chunk(i, "") for i in range(9)]]
    hits = [ScoredChunk(chunk=c, score=1, rank=1, retriever="r") for c in [*local, wiki_chunk(9, "y" * 900)]]
    sources = ContextBuilder(1000).build(hits)
    assert sources[-1].hit.chunk.origin == "external" and 1 < len(sources) < 5
