"""Экспериментальные режимы §1–§5 (inverum.experimental): даты и числа в BM25, max_per_doc, фильтры,
подсветка совпадений, режим auto. §6 — в test_sections.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_config
from fastapi.testclient import TestClient
from test_rerank import GOOD, Base, WordOverlap, answerer, chunk

from inverum.core.models import Chunk, ScoredChunk
from inverum.experimental.auto_answer import AutoAnswerer
from inverum.experimental.doc_limit import DocLimitRetriever
from inverum.experimental.fact_terms import FactAnalyzer
from inverum.experimental.highlight import Highlighter
from inverum.experimental.metadata_filter import FilteredRetriever, SearchFilter
from inverum.index.analyzer import Analyzer
from inverum.index.lexical import BM25Index
from inverum.index.retrievers import BM25Retriever, RerankingRetriever
from inverum.llm.fake import FakeLLMClient

FACTS = FactAnalyzer()


def canon(text: str) -> set[str]:
    return {t for t in FACTS.tokenize(text) if t.startswith(("date_", "num_"))}


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("до 01.03.2024", "1 марта 2024 г."),
        ("1 марта 2024 г.", "2024-03-01"),
        ("8 мая 2023 года", "08.05.2023"),
        ("1 000 000 руб.", "1000000 рублей"),
        ("1 млн рублей", "1 000 000"),
        ("1,5 тыс.", "1500"),
        ("5 тысяч", "5 000"),
    ],
)
def test_same_fact_same_canonical_token(a: str, b: str) -> None:
    assert canon(a) and canon(a) == canon(b)


def test_codes_and_standards() -> None:
    tokens = set(FACTS.tokenize("Приказ № 123-П, ГОСТ Р 57580.1-2017"))
    assert {"123-п", "123п", "57580.1-2017", "57580.1"} <= tokens
    assert "123п" in FACTS.tokenize("приказ 123п")


def test_date_parts_are_not_numbers_and_short_numbers_stay_plain() -> None:
    assert canon("от 3 до 5 лет, 31.07.2020") == {"date_2020_07_31"}
    assert canon("в 2019 году 125 000 сотрудников") == {"num_2019", "num_125000"}


def test_base_analyzer_has_no_fact_terms() -> None:
    old = Analyzer()
    assert not {t for t in old.tokenize("01.03.2024, 1 000 000") if t.startswith(("date_", "num_"))}
    assert old.fingerprint() != FACTS.fingerprint()  # смена анализатора — новый build


def test_bm25_finds_number_written_differently(tmp_path: Path) -> None:
    index = BM25Index(FACTS)
    index.build(["a", "b"], ["Лимит компенсации — 250 000 рублей в год.", "Лимит обучения 25 000 рублей."])
    assert index.search("лимит 250000", 2)[0][0] == "a"
    index.build(["a", "b"], ["Положение утверждено 31.07.2020.", "Положение утверждено 01.08.2021."])
    assert index.search("утверждено 31 июля 2020", 2)[0][0] == "a"


def test_highlight_marks_words_numbers_and_dates() -> None:
    query = "Какой лимит при стаже от 3 до 5 лет, 250000 рублей, с 1 марта 2024?"
    text = "Со стажем от 3 до 5 лет лимит — не более 250 000 руб., действует с 01.03.2024."
    marked = Highlighter(FACTS, query).mark(text, "«", "»")
    assert marked == "Со «стажем» от «3» до «5» «лет» «лимит» — не более «250 000» руб., действует с «01.03.2024»."


# ---------- фильтры по метаданным ----------


def meta_chunk(cid: str, path: str) -> Chunk:
    return Chunk(chunk_id=cid, doc_id=cid.split(":")[0], seq=0, text="текст", context="", content_hash=cid,
                 meta={"source_path": path})  # fmt: skip


def test_search_filter_fields_combine() -> None:
    hr = meta_chunk("a-hr-001__x:c0", "Кадры/A-HR-001.docx")
    pdf = meta_chunk("a-sec-002__y:c0", "A-SEC-002.pdf")
    assert SearchFilter(paths=["кадры/*"]).matches(hr) and not SearchFilter(paths=["кадры/*"]).matches(pdf)
    assert SearchFilter(doc_ids=["a-hr-001"]).matches(hr)  # doc_id контракта, регистр не важен
    assert SearchFilter(formats=[".PDF"]).matches(pdf) and not SearchFilter(formats=["pdf"]).matches(hr)
    assert not SearchFilter(paths=["Кадры/*"], formats=["pdf"]).matches(hr)  # между полями — «и»
    assert SearchFilter(doc_ids=["A-HR-001", "A-SEC-002"]).matches(pdf)  # внутри поля — «или»
    assert SearchFilter().is_empty()


def test_filtered_retriever_fills_k_from_matching_documents() -> None:
    """Фильтр действует до отбора k лучших: подходящий фрагмент находится, даже если он последний."""
    chunks = {
        c.chunk_id: c for c in [meta_chunk(f"d{i}:c", f"d{i}.docx") for i in range(5)] + [meta_chunk("p:c", "p.pdf")]
    }
    index = BM25Index(Analyzer())
    index.build(list(chunks), ["таймаут таймаут"] * 5 + ["таймаут чтения и много других слов"])
    bm25 = BM25Retriever(index, chunks)
    assert "p:c" not in [h.chunk.chunk_id for h in bm25.retrieve("таймаут", 1)]
    hits = FilteredRetriever(bm25, SearchFilter(formats=["pdf"]), len(chunks)).retrieve("таймаут", 1)
    assert [(h.chunk.chunk_id, h.rank) for h in hits] == [("p:c", 1)]
    assert FilteredRetriever(bm25, SearchFilter(paths=["нет/*"]), len(chunks)).retrieve("таймаут", 3) == []


class Fixed:
    name = "r"

    def __init__(self, hits: list[ScoredChunk]) -> None:
        self.hits = hits

    def retrieve(self, query: str, k: int = 4) -> list[ScoredChunk]:
        return self.hits[:k]


def test_doc_limit_keeps_order_and_renumbers() -> None:
    hits = [ScoredChunk(chunk=meta_chunk(f"{d}:c{i}", f"{d}.docx"), score=1 - i / 10, rank=i, retriever="r")
            for i, d in enumerate(["a", "a", "a", "b", "a", "c"], 1)]  # fmt: skip
    limited = DocLimitRetriever(Fixed(hits), max_per_doc=2, pool=6).retrieve("", 4)
    assert [h.chunk.chunk_id for h in limited] == ["a:c1", "a:c2", "b:c4", "c:c6"]
    assert [h.rank for h in limited] == [1, 2, 3, 4]


def test_doc_limit_applies_after_rescoring() -> None:
    """max_per_doc применяется к итоговому порядку reranker-а, а не к кандидатам гибрида."""
    reranked = RerankingRetriever(Base(), WordOverlap(), candidates=3)
    hits = DocLimitRetriever(reranked, max_per_doc=1, pool=3).retrieve("таймаут соединения", k=3)
    assert [h.chunk.chunk_id for h in hits] == ["d:c2"]  # все кандидаты из одного документа «d»


def test_experimental_modes_are_off_by_default(tmp_path: Path, dataset: Path) -> None:
    """Без явного включения: фильтр — HTTP 400 (не тихий поиск по всему корпусу), подсветки нет."""
    from inverum.index.embedders import HashEmbedder
    from inverum.pipeline.service import ServiceState, create_app

    cfg = make_config(tmp_path, dataset)
    assert not cfg.index.analyzer.canonical and cfg.retrieval.max_per_doc == 0 and cfg.answer.mode == "answer"
    state = ServiceState(cfg, None, embedder=HashEmbedder(dim=512), llm=FakeLLMClient([GOOD] * 5))
    client = TestClient(create_app(state))
    assert client.post("/index", json={}).status_code == 200
    assert "highlights" not in client.post("/search", json={"query": "таймаут"}).json()["retrieved"][0]
    for path, body in [("/search", {"query": "таймаут"}), ("/ask", {"question": "Какой таймаут?"})]:
        response = client.post(path, json={**body, "filters": {"formats": ["pdf"]}})
        assert response.status_code == 400 and "retrieval.filters" in response.json()["error_message"]


def test_service_search_filters_and_highlights(tmp_path: Path, dataset: Path) -> None:
    from inverum.index.embedders import HashEmbedder
    from inverum.pipeline.service import ServiceState, create_app

    cfg = make_config(tmp_path, dataset, retrieval={"filters": True, "highlight": True})
    state = ServiceState(cfg, None, embedder=HashEmbedder(dim=512), llm=FakeLLMClient([GOOD] * 5))
    client = TestClient(create_app(state))
    assert client.post("/index", json={}).status_code == 200

    body = client.post("/search", json={"query": "таймаут соединения 30 секунд", "k": 3}).json()
    top = body["retrieved"][0]
    assert top["highlights"], top
    assert "таймаут" in top["excerpt"][slice(*top["highlights"][0])].lower()

    only_hr = {"query": "таймаут соединения", "k": 5, "filters": {"paths": ["Кадры/*"]}}
    hits = client.post("/search", json=only_hr).json()["retrieved"]
    assert hits and all("отпуск" in h["citation"].lower() for h in hits)

    ask = client.post("/ask", json={"question": "Какой таймаут?", "filters": {"formats": ["pdf"]}}).json()
    assert ask["retrieved"] and all(h["doc_id"] == "Регламент шлюза (копия)" for h in ask["retrieved"])


# ---------- режим auto ----------


def auto(llm: FakeLLMClient):  # noqa: ANN201
    return answerer(
        WordOverlap(), min_score=0.1, llm=llm, cls=AutoAnswerer, auto_min_score=0.5, scored_by="rerank"
    )  # 2 из 4 слов вопроса


def test_auto_answers_factual_question_with_fragment_without_llm() -> None:
    llm = FakeLLMClient([GOOD])
    a, sink = auto(llm)
    answer = a.ask("Сколько длится таймаут соединения")
    assert answer.route == "search" and answer.status == "answered" and not llm.calls
    assert answer.text == CHUNK_TEXT and answer.citations[0].chunk_id == "d:c2"
    route = next(s for s in sink.traces[-1]["stages"] if s["stage"] == "route")
    assert route["factual"] is True and route["route"] == "search"


CHUNK_TEXT = chunk(2, "таймаут соединения 30 секунд").text


def test_auto_uses_llm_for_open_question_or_weak_fragment() -> None:
    llm = FakeLLMClient([GOOD, GOOD])
    a, _ = auto(llm)
    assert a.ask("Опишите порядок настройки: таймаут соединения").route == "llm"  # не фактологический вопрос
    assert a.ask("Сколько длится таймаут чтения").route == "llm"  # фрагмент слабее порога
    assert len(llm.calls) == 2


def test_contract_view_shows_route() -> None:
    from inverum.core.config import AppConfig
    from inverum.pipeline.contract import ask_view

    a, _ = auto(FakeLLMClient([GOOD]))
    cfg = AppConfig.model_validate({"source": {"root": "."}})
    view = ask_view(a.ask("Сколько длится таймаут соединения"), cfg, "local_only")
    assert view["status"] == "answered" and view["sources"] and view["detail"]["route"] == "search"
    json.dumps(view, ensure_ascii=False)
