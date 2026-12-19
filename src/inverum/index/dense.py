"""Векторный индекс, который сравнивает запрос со всеми сохранёнными векторами."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from inverum.core.observability import traced


class NumpyFlatIndex:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._vectors = np.zeros((0, 0), dtype=np.float32)

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        if len(ids) != len(vectors):
            raise ValueError(f"ids ({len(ids)}) и vectors ({len(vectors)}) разной длины")
        vectors = np.asarray(vectors, dtype=np.float32)
        self._vectors = vectors if not self._ids else np.vstack([self._vectors, vectors])
        self._ids.extend(ids)

    @traced
    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self._ids:
            return []
        scores = self._vectors @ np.asarray(query, dtype=np.float32).reshape(-1)  # векторы L2-нормированы
        k = min(k, len(self._ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self._ids[i], float(scores[i])) for i in top]

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self._vectors)
        (path / "ids.json").write_text(json.dumps(self._ids, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> NumpyFlatIndex:
        index = cls()
        index._vectors = np.load(path / "vectors.npy")
        index._ids = json.loads((path / "ids.json").read_text(encoding="utf-8"))
        return index
