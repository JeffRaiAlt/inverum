"""Сборка контекста для LLM: пронумерованные источники в пределах бюджета токенов (stage2 §4.2)."""

from __future__ import annotations

from dataclasses import dataclass

from inverum.core.models import ScoredChunk
from inverum.core.observability import traced


@dataclass(frozen=True)
class Source:
    n: int  # номер [n], на который ссылается ответ
    hit: ScoredChunk

    @property
    def citation(self) -> str:
        return str(self.hit.chunk.meta.get("citation") or self.hit.chunk.chunk_id)


def estimate_tokens(text: str) -> int:
    """Консервативная оценка без токенизатора LLM: ~3 символа на токен для русского текста."""
    return len(text) // 3 + 1


class ContextBuilder:
    def __init__(self, budget_tokens: int = 4000) -> None:
        self.budget_tokens = budget_tokens

    @traced
    def build(self, hits: list[ScoredChunk]) -> list[Source]:
        """Фрагменты идут по порядку релевантности, пока не кончится бюджет (минимум один).
        Внешние стоят последними, но место под них отложено заранее: иначе длинные документы их вытеснят."""
        external = [h for h in hits if h.chunk.origin == "external"]
        budget = self.budget_tokens - sum(map(self._cost, external))
        local: list[ScoredChunk] = []
        for hit in (h for h in hits if h.chunk.origin == "local"):
            cost = self._cost(hit)
            if local and cost > budget:
                break
            local.append(hit)
            budget -= cost
        return [Source(n=i, hit=h) for i, h in enumerate([*local, *external], 1)]

    @staticmethod
    def _cost(hit: ScoredChunk) -> int:
        return estimate_tokens(hit.chunk.text) + estimate_tokens(str(hit.chunk.meta.get("citation", ""))) + 8
