"""ЭКСПЕРИМЕНТАЛЬНО §5: режим auto (``answer.mode = "auto"``, ``answer.auto_min_score``).

На короткий вопрос о значении (срок, номер, сумма) ответ — лучший фрагмент целиком, без LLM.
"""

from __future__ import annotations

import re
from typing import Any

from inverum.answer.answerer import Answerer
from inverum.core.models import Answer, Citation, ScoredChunk
from inverum.core.observability import TraceRecorder, traced

# Вопросы, на которые ответ — одно значение из документа (срок, номер, сумма, дата, контакт).
_FACTUAL_RE = re.compile(
    r"^(?:когда|сколько|в какой срок|какой срок|в течение какого|какого числа|какой номер|под каким номером|"
    r"какой телефон|какой адрес|на какой адрес|по какому адресу|какая сумма|какой размер|какой лимит|"
    r"какова сумма|каков размер|каков срок)\b",
    re.IGNORECASE,
)
MAX_WORDS = 12


def is_factual(query: str) -> bool:
    """Правило без ML: короткий вопрос, который начинается с вопроса о значении."""
    query = query.strip()
    return len(query.split()) <= MAX_WORDS and bool(_FACTUAL_RE.match(query))


class AutoAnswerer(Answerer):
    """Обычный ``Answerer``, который перед LLM проверяет, не годится ли в ответ сам фрагмент."""

    def __init__(self, *, auto_min_score: float, scored_by: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.auto_min_score = auto_min_score
        self.scored_by = scored_by  # порог имеет смысл только для оценок этого ретривера (reranker)

    @traced
    def answer(self, rec: TraceRecorder, query: str, hits: list[ScoredChunk]) -> Answer:
        local_only = all(h.chunk.origin == "local" for h in hits)
        if local_only and hits[0].retriever == self.scored_by:
            with rec.stage("route") as s:
                factual = is_factual(query)
                route = "search" if factual and hits[0].score >= self.auto_min_score else "llm"
                s.set(factual=factual, top_score=round(hits[0].score, 4), min_score=self.auto_min_score, route=route)
            if route == "search":
                return self._fragment(rec.trace["trace_id"], hits)
        return super().answer(rec, query, hits)

    @staticmethod
    def _fragment(tid: str, hits: list[ScoredChunk]) -> Answer:
        """Лучший фрагмент как есть, с цитатой на него. Ничего не перефразируется."""
        chunk = hits[0].chunk
        citation = Citation(
            n=1,
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            citation=str(chunk.meta.get("citation", "")),
            source_path=str(chunk.meta.get("source_path", "")),
        )
        return Answer(status="answered", text=chunk.text, citations=[citation], hits=hits, route="search", trace_id=tid)
