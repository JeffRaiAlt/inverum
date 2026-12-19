"""Ретриверы: dense, BM25 и гибрид с RRF (stage2 §1). Все возвращают ``list[ScoredChunk]``."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Mapping, Sequence

from inverum.core.interfaces import Embedder, LexicalIndex, Reranker, Retriever, VectorIndex
from inverum.core.models import Chunk, ScoredChunk
from inverum.core.observability import get_logger, submit_with_context, traced

log = get_logger(__name__)


def _to_scored(hits: list[tuple[str, float]], chunks: Mapping[str, Chunk], name: str) -> list[ScoredChunk]:
    return [
        ScoredChunk(chunk=chunks[cid], score=score, rank=i, retriever=name)
        for i, (cid, score) in enumerate(hits, start=1)
    ]


class DenseRetriever:
    name = "dense"

    def __init__(self, embedder: Embedder, index: VectorIndex, chunks: Mapping[str, Chunk]) -> None:
        self.embedder = embedder
        self.index = index
        self.chunks = chunks

    @traced
    def retrieve(self, query: str, k: int = 4) -> list[ScoredChunk]:
        if not query.strip():
            return []
        vector = self.embedder.embed([query], kind="query")[0]
        return _to_scored(self.index.search(vector, k), self.chunks, self.name)


class BM25Retriever:
    name = "bm25"

    def __init__(self, index: LexicalIndex, chunks: Mapping[str, Chunk]) -> None:
        self.index = index
        self.chunks = chunks

    @traced
    def retrieve(self, query: str, k: int = 4) -> list[ScoredChunk]:
        if not query.strip():
            return []
        return _to_scored(self.index.search(query, k), self.chunks, self.name)


@traced
def rrf_fuse(
    rankings: Mapping[str, Sequence[ScoredChunk]], k_rrf: int = 60
) -> list[tuple[Chunk, float, dict[str, int]]]:
    """RRF(d) = Σ 1 / (k_rrf + rank_i(d)): работает по рангам, шкалы оценок нормировать не нужно."""
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    chunks: dict[str, Chunk] = {}
    for name, hits in rankings.items():
        for hit in hits:
            cid = hit.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k_rrf + hit.rank)
            ranks.setdefault(cid, {})[name] = hit.rank
            chunks[cid] = hit.chunk
    order = sorted(scores, key=lambda cid: (-scores[cid], min(ranks[cid].values()), cid))
    return [(chunks[cid], scores[cid], ranks[cid]) for cid in order]


class HybridRetriever:
    """Параллельно опрашивает ретриверы и сливает выдачи RRF. Упавший ретривер пропускается.
    Фрагменты с одинаковым текстом (``content_hash``) в выдаче не повторяются: служебная плашка в начале
    документов или повтор внутри документа не занимают места полезных фрагментов в top-k."""

    name = "hybrid"

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        k_rrf: int = 60,
        candidates_per_retriever: int = 50,
    ) -> None:
        if not retrievers:
            raise ValueError("гибриду нужен хотя бы один ретривер")
        self.retrievers = list(retrievers)
        self.k_rrf = k_rrf
        self.candidates = candidates_per_retriever

    @traced
    def retrieve(self, query: str, k: int = 4) -> list[ScoredChunk]:
        if not query.strip():
            log.warning("empty_query")
            return []
        rankings: dict[str, list[ScoredChunk]] = {}
        with ThreadPoolExecutor(max_workers=len(self.retrievers)) as pool:
            futures = {r.name: submit_with_context(pool, r.retrieve, query, self.candidates) for r in self.retrievers}
            for name, future in futures.items():
                try:
                    rankings[name] = future.result()
                except Exception:
                    log.error("retriever_failed", retriever=name, exc_info=True)
        if not rankings:
            raise RuntimeError("все ретриверы гибрида завершились ошибкой")

        out: list[ScoredChunk] = []
        seen_hashes: set[str] = set()
        for chunk, score, ranks in rrf_fuse(rankings, self.k_rrf):
            if chunk.content_hash in seen_hashes:
                continue
            seen_hashes.add(chunk.content_hash)
            out.append(ScoredChunk(chunk=chunk, score=score, rank=len(out) + 1, retriever=self.name, ranks=ranks))
            if len(out) >= k:
                break
        return out


class RerankingRetriever:
    """Декоратор над ретривером (stage2 §2.1): берёт ``candidates`` кандидатов и переупорядочивает их reranker-ом.
    Если reranker упал, возвращается исходный порядок (в ``ranks`` нет ключа reranker-а, в логе ``rerank_skipped``)."""

    def __init__(self, base: Retriever, reranker: Reranker, candidates: int = 30) -> None:
        self.base = base
        self.reranker = reranker
        self.candidates = candidates
        self.name = reranker.name

    @traced
    def retrieve(self, query: str, k: int = 4) -> list[ScoredChunk]:
        candidates = self.base.retrieve(query, max(k, self.candidates))
        try:
            return self.reranker.rerank(query, candidates, k)
        except Exception:
            log.error("rerank_skipped", reranker=self.reranker.name, exc_info=True)
            return candidates[:k]
