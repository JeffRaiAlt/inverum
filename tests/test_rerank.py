"""Reranker без настоящей модели: порядок, откат при сбое, порог отказа до LLM."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from inverum.answer.answerer import Answerer
from inverum.answer.context import ContextBuilder
from inverum.answer.planner import Planner
from inverum.answer.prompts import PromptTemplate
from inverum.answer.validators import VALIDATORS
from inverum.core.models import Chunk, ScoredChunk
from inverum.core.observability import MemoryTraceSink
from inverum.index.rerankers import reorder
from inverum.index.retrievers import RerankingRetriever
from inverum.llm.fake import FakeLLMClient

PROMPT = Path(__file__).parents[1] / "prompts" / "answer" / "v1"


def chunk(n: int, text: str) -> Chunk:
    return Chunk(chunk_id=f"d:c{n}", doc_id="d", seq=n, text=text, context="", content_hash=str(n),
                 meta={"citation": f"Документ, п. {n}", "source_path": "d.docx"})  # fmt: skip


CHUNKS = [chunk(1, "каталог курсов: офисный стиль"), chunk(2, "таймаут соединения 30 секунд"), chunk(3, "отпуск")]


class Base:
    name = "hybrid"

    def __init__(self) -> None:
        self.asked_k: list[int] = []

    def retrieve(self, query: str, k: int = 4) -> list[ScoredChunk]:
        self.asked_k.append(k)
        return [ScoredChunk(chunk=c, score=0.03, rank=i, retriever=self.name) for i, c in enumerate(CHUNKS[:k], 1)]


class WordOverlap:
    """Подделка cross-encoder-а: доля слов вопроса во фрагменте."""

    name = "rerank"

    def rerank(self, query: str, candidates: Sequence[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        words = set(query.lower().split())
        scores = [len(words & set(h.chunk.text.split())) / len(words) for h in candidates]
        return reorder(candidates, scores, top_k, self.name)


class Broken:
    name = "rerank"

    def rerank(self, query: str, candidates: Sequence[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        raise RuntimeError("модель не загрузилась")


def test_rerank_reorders_and_keeps_previous_rank() -> None:
    base = Base()
    hits = RerankingRetriever(base, WordOverlap(), candidates=3).retrieve("таймаут соединения", k=2)
    assert base.asked_k == [3]  # переоцениваются candidates кандидатов, наружу — k
    assert [h.chunk.chunk_id for h in hits] == ["d:c2", "d:c1"]
    assert hits[0].retriever == "rerank" and hits[0].score == 1.0 and hits[0].ranks == {"hybrid": 2}


def test_rerank_failure_falls_back_to_base_order() -> None:
    hits = RerankingRetriever(Base(), Broken(), candidates=3).retrieve("таймаут", k=2)
    assert [h.chunk.chunk_id for h in hits] == ["d:c1", "d:c2"] and hits[0].retriever == "hybrid"


def answerer(
    reranker: object, min_score: float, llm: FakeLLMClient, cls: type[Answerer] = Answerer, **extra: object
) -> tuple[Planner, MemoryTraceSink]:
    sink = MemoryTraceSink()
    a = cls(
        llm=llm,
        prompt=PromptTemplate(PROMPT),
        context_builder=ContextBuilder(4000),
        validators=VALIDATORS,
        **extra,
    )
    retriever = RerankingRetriever(Base(), reranker, candidates=3)  # type: ignore[arg-type]
    return Planner(retriever, a, sink, min_score=min_score), sink


GOOD = json.dumps({"answerable": True, "answer": "30 секунд [1].", "citations": [{"source": 1, "quote": "30 секунд"}]},
                  ensure_ascii=False)  # fmt: skip


def test_gate_refuses_without_llm_when_best_fragment_is_weak() -> None:
    llm = FakeLLMClient([GOOD])
    a, sink = answerer(WordOverlap(), min_score=0.5, llm=llm)
    answer = a.ask("требования к дресс-коду сотрудников")
    assert (answer.status, answer.refusal_reason) == ("refused", "low_relevance")
    assert answer.hits and not llm.calls  # найденное отдаётся, LLM не вызывается
    gate = next(s for s in sink.traces[-1]["stages"] if s["stage"] == "gate")
    assert gate["passed"] is False and gate["min_score"] == 0.5


def test_gate_passes_strong_fragment_to_llm() -> None:
    a, sink = answerer(WordOverlap(), min_score=0.5, llm=FakeLLMClient([GOOD]))
    assert a.ask("таймаут соединения").status == "answered"
    assert [s["stage"] for s in sink.traces[-1]["stages"]] == ["retrieve", "gate", "context", "llm", "validate"]


def test_gate_skipped_when_reranker_failed() -> None:
    """Оценки RRF (≈0.03) — не вероятности: при сбое reranker-а порог не применяется."""
    a, _ = answerer(Broken(), min_score=0.5, llm=FakeLLMClient([GOOD]))
    assert a.ask("таймаут соединения").status == "answered"


def test_service_reuses_reranker_across_reindex(tmp_path: Path, dataset: Path) -> None:
    """Модель reranker-а грузится один раз при старте, а не на каждый POST /index."""
    from conftest import make_config

    from inverum.index.embedders import HashEmbedder
    from inverum.pipeline.service import ServiceState

    reranker = WordOverlap()
    state = ServiceState(make_config(tmp_path, dataset), None, embedder=HashEmbedder(dim=512),
                         llm=FakeLLMClient([GOOD]), trace_sink=MemoryTraceSink(), reranker=reranker)  # fmt: skip
    state.reindex(None)
    state.reindex(None)
    assert state.runtime is not None and state.runtime.reranker is reranker
