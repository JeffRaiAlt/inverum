"""ЭКСПЕРИМЕНТАЛЬНО §2: не больше N фрагментов одного документа в выдаче (``retrieval.max_per_doc``)."""

from __future__ import annotations

from inverum.core.interfaces import Retriever
from inverum.core.models import ScoredChunk
from inverum.core.observability import traced


class DocLimitRetriever:
    """Декоратор: берёт у ретривера ``pool`` лучших фрагментов и оставляет не больше ``max_per_doc`` на документ.

    Порядок сохраняется, ранги пересчитываются. Поверх reranker-а ограничение действует уже на его порядок:
    лучший фрагмент не выпадет из-за места в гибриде.
    """

    def __init__(self, base: Retriever, max_per_doc: int, pool: int) -> None:
        if max_per_doc < 1:
            raise ValueError("max_per_doc должен быть не меньше 1")
        self.base = base
        self.max_per_doc = max_per_doc
        self.pool = pool
        self.name = base.name

    @traced
    def retrieve(self, query: str, k: int = 4) -> list[ScoredChunk]:
        per_doc: dict[str, int] = {}
        out: list[ScoredChunk] = []
        for hit in self.base.retrieve(query, max(k, self.pool)):
            doc = hit.chunk.doc_id
            if per_doc.get(doc, 0) >= self.max_per_doc:
                continue
            per_doc[doc] = per_doc.get(doc, 0) + 1
            out.append(hit.model_copy(update={"rank": len(out) + 1}))
            if len(out) >= k:
                break
        return out
