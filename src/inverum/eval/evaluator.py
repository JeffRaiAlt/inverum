"""Самопроверка поиска без разметки (``chunk_self``) и общий контейнер результатов оценки.

Оценка по вопросам с разметкой — в формате контракта: ``inverum.pipeline.contract_eval``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from inverum.core.interfaces import Retriever
from inverum.core.models import Chunk
from inverum.core.observability import get_logger, traced
from inverum.eval.metrics import mean

log = get_logger(__name__)
Tick = Callable[[], None]  # отметка «ещё один шаг готов» для индикатора хода оценки


def no_tick() -> None:
    pass


@dataclass
class EvalResult:
    metrics: dict[str, Any] = field(default_factory=dict)
    per_query: list[dict[str, Any]] = field(default_factory=list)
    answers: list[dict[str, Any]] = field(default_factory=list)


class Evaluator:
    def __init__(self, retrievers: Mapping[str, Retriever], chunks: Sequence[Chunk]) -> None:
        self.retrievers = dict(retrievers)
        self.chunks = list(chunks)

    @traced
    def chunk_self(self, sample: int, seed: int, result: EvalResult, tick: Tick = no_tick) -> None:
        """Запрос = текст чанка; ожидается сам чанк (или его дубль) на первом месте.
        Hit@1 < 0.95 — признак ошибки в проводке (рассинхрон id↔вектор, префиксы, обрезка)."""
        rng = random.Random(seed)
        chunks = rng.sample(self.chunks, min(sample, len(self.chunks)))
        table = {}
        for name, retriever in self.retrievers.items():
            hits1 = []
            for c in chunks:
                hits = retriever.retrieve(c.text, 1)
                hits1.append(1.0 if hits and hits[0].chunk.content_hash == c.content_hash else 0.0)
                tick()
            table[name] = {"hit@1": mean(hits1)}
        result.metrics["chunk_self"] = {"sample": len(chunks), "by_retriever": table}
