"""BM25-индекс на bm25s; токенизацию делает наш ``Analyzer``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import bm25s
import numpy as np

from inverum.core.observability import traced
from inverum.index.analyzer import Analyzer


class BM25Index:
    def __init__(self, analyzer: Analyzer, k1: float = 1.2, b: float = 0.75) -> None:
        self.analyzer = analyzer
        self.k1 = k1
        self.b = b
        self._bm25: bm25s.BM25 | None = None
        self._ids: list[str] = []

    def build(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        self._ids = list(ids)
        self._bm25 = bm25s.BM25(k1=self.k1, b=self.b)
        corpus = [self.analyzer.tokenize(t) or ["∅"] for t in texts]  # пустой документ ломает bm25s
        self._bm25.index(corpus, show_progress=False)

    @traced
    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            raise RuntimeError("индекс BM25 не построен и не загружен")
        tokens = self.analyzer.tokenize(query)
        if not tokens or not self._ids:
            return []
        scores = np.asarray(self._bm25.get_scores(tokens), dtype=np.float32)
        k = min(k, len(self._ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self._ids[i], float(scores[i])) for i in top if scores[i] > 0]

    def save(self, path: Path) -> None:
        assert self._bm25 is not None
        path.mkdir(parents=True, exist_ok=True)
        self._bm25.save(str(path), show_progress=False)
        (path / "ids.json").write_text(json.dumps(self._ids, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, analyzer: Analyzer) -> BM25Index:
        index = cls(analyzer)
        index._bm25 = bm25s.BM25.load(str(path), show_progress=False)
        index.k1, index.b = index._bm25.k1, index._bm25.b
        index._ids = json.loads((path / "ids.json").read_text(encoding="utf-8"))
        return index
