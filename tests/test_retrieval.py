from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from inverum.core.models import Chunk, ScoredChunk
from inverum.eval.metrics import first_relevant_rank, hit_at_k, reciprocal_rank
from inverum.index.analyzer import Analyzer
from inverum.index.dense import NumpyFlatIndex
from inverum.index.lexical import BM25Index
from inverum.index.retrievers import HybridRetriever, rrf_fuse


def chunk(cid: str, text: str = "x") -> Chunk:
    return Chunk(chunk_id=cid, doc_id="d", seq=0, text=text, context="", content_hash=cid)


def scored(ids: list[str], name: str) -> list[ScoredChunk]:
    return [ScoredChunk(chunk=chunk(c), score=1.0, rank=i, retriever=name) for i, c in enumerate(ids, 1)]


def test_rrf_by_hand() -> None:
    fused = rrf_fuse({"bm25": scored(["a", "b", "c"], "bm25"), "dense": scored(["b", "c", "d"], "dense")}, k_rrf=60)
    order = [c.chunk_id for c, _, _ in fused]
    assert order == ["b", "c", "a", "d"]
    score_b = dict((c.chunk_id, s) for c, s, _ in fused)["b"]
    assert score_b == pytest.approx(1 / 62 + 1 / 61)
    assert dict((c.chunk_id, r) for c, _, r in fused)["b"] == {"bm25": 2, "dense": 1}


class _Fixed:
    def __init__(self, name: str, ids: list[str], fail: bool = False) -> None:
        self.name, self.ids, self.fail = name, ids, fail

    def retrieve(self, query: str, k: int = 4) -> list[ScoredChunk]:
        if self.fail:
            raise RuntimeError("упал")
        return scored(self.ids[:k], self.name)


def test_hybrid_survives_failed_retriever() -> None:
    hybrid = HybridRetriever([_Fixed("bm25", ["a", "b"]), _Fixed("dense", [], fail=True)])
    assert [h.chunk.chunk_id for h in hybrid.retrieve("q", 5)] == ["a", "b"]
    assert hybrid.retrieve("   ", 5) == []


def test_hybrid_skips_same_text() -> None:
    """Одинаковый текст (служебная плашка в разных документах) попадает в выдачу один раз, всегда."""

    class _Same(_Fixed):
        def retrieve(self, query: str, k: int = 4) -> list[ScoredChunk]:
            hits = super().retrieve(query, k)
            return [h.model_copy(update={"chunk": h.chunk.model_copy(update={"content_hash": "плашка"})})
                    if h.chunk.chunk_id in ("a", "b") else h for h in hits]  # fmt: skip

    hybrid = HybridRetriever([_Same("bm25", ["a", "b", "c"])])
    assert [h.chunk.chunk_id for h in hybrid.retrieve("q", 5)] == ["a", "c"]


def test_analyzer_keeps_compound_tokens() -> None:
    tokens = Analyzer().tokenize("Пункт 3.2.1 приказа № 123-П от Ёлкина")
    assert "3.2.1" in tokens and "123-п" in tokens and "123" in tokens
    assert "елкин" in tokens  # ё→е и стемминг
    assert Analyzer().tokenize("таймаута") == Analyzer().tokenize("таймауты")


def test_bm25_save_load(tmp_path: Path) -> None:
    index = BM25Index(Analyzer())
    index.build(["a", "b", "c"], ["таймаут соединения 30 секунд", "срок действия сертификата", "порт 8443"])
    assert index.search("какой таймаут соединения", 2)[0][0] == "a"
    index.save(tmp_path / "bm25")
    loaded = BM25Index.load(tmp_path / "bm25", Analyzer())
    assert loaded.search("порт 8443", 1)[0][0] == "c"
    assert loaded.search("несуществующееслово", 3) == []


def test_numpy_index(tmp_path: Path) -> None:
    index = NumpyFlatIndex()
    index.add(["a", "b"], np.array([[1, 0], [0, 1]], dtype=np.float32))
    assert index.search(np.array([0.1, 0.9]), 1) == [("b", pytest.approx(0.9))]
    index.save(tmp_path / "dense")
    assert NumpyFlatIndex.load(tmp_path / "dense").search(np.array([1.0, 0.0]), 5)[0][0] == "a"


def test_metrics() -> None:
    hits = scored(["a", "b", "c"], "x")
    rank = first_relevant_rank(hits, lambda c: c.chunk_id == "b")
    assert rank == 2
    assert (hit_at_k(rank, 1), hit_at_k(rank, 3)) == (0.0, 1.0)
    assert reciprocal_rank(rank, 10) == 0.5 and reciprocal_rank(None, 10) == 0.0
