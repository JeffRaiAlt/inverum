"""Метрики поиска. Hit@k (в задании — Recall@k) = доля вопросов с ≥1 релевантным во top-k;
MRR@k = среднее 1/rank первого релевантного во top-k (иначе 0)."""

from __future__ import annotations

from typing import Callable, Sequence

from inverum.core.models import Chunk, ScoredChunk


def first_relevant_rank(hits: Sequence[ScoredChunk], is_relevant: Callable[[Chunk], bool]) -> int | None:
    for hit in hits:
        if is_relevant(hit.chunk):
            return hit.rank
    return None


def hit_at_k(rank: int | None, k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(rank: int | None, k: int) -> float:
    return 1.0 / rank if rank is not None and rank <= k else 0.0


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None
