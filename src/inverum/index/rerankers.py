"""Reranker-ы (stage2 §2): cross-encoder кодирует вопрос и фрагмент вместе и оценивает их связь точнее,
чем сравнение двух независимых векторов. Оценка — sigmoid от логита, вероятность релевантности в [0, 1]."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Sequence

from inverum.core.models import Chunk, ScoredChunk
from inverum.core.observability import get_logger, traced

log = get_logger(__name__)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def reorder(candidates: Sequence[ScoredChunk], scores: Sequence[float], top_k: int, name: str) -> list[ScoredChunk]:
    """Новый порядок по оценкам; прежний ранг кандидата сохраняется в ``ranks`` под именем его ретривера."""
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].rank))
    out = []
    for new_rank, i in enumerate(order[:top_k], start=1):
        hit = candidates[i]
        ranks = {**hit.ranks, hit.retriever: hit.rank}
        out.append(ScoredChunk(chunk=hit.chunk, score=scores[i], rank=new_rank, retriever=name, ranks=ranks))
    return out


class CrossEncoderReranker:
    """Локальный cross-encoder через sentence-transformers (``BAAI/bge-reranker-v2-m3`` по умолчанию)."""

    name = "rerank"

    def __init__(
        self,
        model: str,
        text_of: Callable[[Chunk], str],
        revision: str | None = None,
        batch_size: int = 8,
        max_length: int = 512,
        device: str = "auto",
        cache_folder: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        import torch
        from sentence_transformers import CrossEncoder  # тяжёлый импорт — только при использовании

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if revision is None:
            log.warning("model_revision_not_pinned", model=model)
        t0 = time.perf_counter()
        log.info("reranker_loading", model=model, revision=revision, device=device)
        self._model = CrossEncoder(
            model,
            revision=revision,
            device=device,
            max_length=max_length,
            cache_folder=cache_folder,
            local_files_only=local_files_only,
        )
        self._identity = torch.nn.Identity()  # логиты как есть: sigmoid считаем сами, шкала явная
        self.text_of = text_of
        self.batch_size = batch_size
        self.model_id = model
        self.revision = revision
        log.info("reranker_loaded", model=model, seconds=round(time.perf_counter() - t0, 1))

    @traced
    def rerank(self, query: str, candidates: Sequence[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        pairs = [(query, self.text_of(h.chunk)) for h in candidates]
        logits = self._model.predict(
            pairs, batch_size=self.batch_size, activation_fn=self._identity, show_progress_bar=False
        )
        return reorder(candidates, [_sigmoid(float(x)) for x in logits], top_k, self.name)
