"""Embedder-ы: sentence-transformers (основной) и детерминированный хэш-embedder для тестов."""

from __future__ import annotations

import hashlib
import os
import time
from typing import Sequence

import numpy as np

from inverum.core.interfaces import EmbedKind, TokenCounter
from inverum.core.observability import get_logger, traced
from inverum.core.text import RegexTokenCounter

log = get_logger(__name__)


class _HfTokenCounter:
    """Считает токены тем же токенизатором, что и модель, вместе с префиксом passage."""

    def __init__(self, tokenizer: object, prefix: str) -> None:
        self._tokenizer = tokenizer
        self._prefix = prefix

    def count(self, text: str) -> int:
        # verbose=False: считаем длину ещё не нарезанного текста, предупреждение «515 > 512» здесь ложное;
        # о реальном обрезании фрагмента сообщает embed_truncated
        encoded = self._tokenizer(self._prefix + text, add_special_tokens=True, verbose=False)  # type: ignore[operator]
        return len(encoded["input_ids"])


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model: str,
        revision: str | None = None,
        query_prefix: str = "",
        passage_prefix: str = "",
        batch_size: int = 32,
        device: str = "auto",
        cache_folder: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from sentence_transformers import SentenceTransformer  # тяжёлый импорт — только при использовании
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()

        if device == "auto":
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        if revision is None:
            log.warning("model_revision_not_pinned", model=model)
        t0 = time.perf_counter()
        log.info("model_loading", model=model, revision=revision, device=device)
        self._model = SentenceTransformer(
            model, revision=revision, device=device, cache_folder=cache_folder, local_files_only=local_files_only
        )
        self.model_id = model
        self.revision = revision
        self.device = device
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = batch_size
        get_dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(get_dim() or 0)
        self.max_tokens = int(self._model.max_seq_length)
        log.info(
            "model_loaded",
            model=model,
            dim=self.dim,
            max_tokens=self.max_tokens,
            seconds=round(time.perf_counter() - t0, 1),
        )

    def token_counter(self) -> TokenCounter:
        return _HfTokenCounter(self._model.tokenizer, self.passage_prefix)

    @traced
    def embed(self, texts: Sequence[str], kind: EmbedKind) -> np.ndarray:
        prefix = self.query_prefix if kind == "query" else self.passage_prefix
        prefixed = [prefix + t for t in texts]
        if kind == "passage":
            counter = self.token_counter()
            truncated = sum(1 for t in texts if counter.count(t) > self.max_tokens)
            if truncated:
                log.warning("embed_truncated", count=truncated, max_tokens=self.max_tokens)
        vectors = self._model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashEmbedder:
    """Детерминированные «эмбеддинги» по хэшам токенов: тесты без сети и моделей. Размер вектора не настраивается
    в конфиге: у настоящей модели он свой, а заглушке хватает постоянного."""

    def __init__(self, dim: int = 512) -> None:
        self.model_id = f"hash-{dim}"
        self.revision = "1"
        self.dim = dim
        self.max_tokens = 100_000
        self._counter = RegexTokenCounter()

    def token_counter(self) -> TokenCounter:
        return self._counter

    @traced
    def embed(self, texts: Sequence[str], kind: EmbedKind) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in text.lower().split():
                h = int.from_bytes(hashlib.md5(token.encode("utf-8")).digest()[:4], "little")
                out[i, h % self.dim] += 1.0
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out
