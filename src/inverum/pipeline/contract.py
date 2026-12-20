"""Схема единого контракта проверки (docs/contract.md): ``Answer`` ядра -> JSON ответа ``POST /ask``.

Одна функция используется и сервисом, и оценкой: схема вывода у них гарантированно одинаковая.
Внутри ядра документ идентифицируется ``имя__sha256`` (различает версии и копии);
наружу отдаётся ``doc_id`` = имя файла без расширения, как требует контракт.
"""

from __future__ import annotations

from collections import Counter
from pathlib import PurePosixPath
from typing import Any

from inverum.core.config import AppConfig
from inverum.core.models import Answer, Chunk, Document, ExternalReport, Mode, ScoredChunk

# Статус ядра -> статус контракта. Отказ — insufficient_evidence; сбой LLM — error (но retrieved отдаётся всегда).
STATUS = {"answered": "answered", "refused": "insufficient_evidence", "degraded": "error", "error": "error"}


def contract_doc_id(source_path: str) -> str:
    return PurePosixPath(source_path.replace("\\", "/")).stem


def doc_id_collisions(documents: list[Document]) -> dict[str, list[str]]:
    """Разные файлы с одинаковым именем в разных папках дают одинаковый doc_id контракта."""
    counts = Counter(contract_doc_id(d.source_path) for d in documents)
    out: dict[str, list[str]] = {}
    for d in documents:
        key = contract_doc_id(d.source_path)
        if counts[key] > 1:
            out.setdefault(key, []).append(d.source_path)
    return out


def external_status(cfg: AppConfig, mode: Mode, report: ExternalReport | None = None) -> dict[str, Any]:
    if mode == "local_only" or not cfg.external.enabled:
        return {"used": False, "status": "disabled"}
    if report is None:  # до внешнего источника дело не дошло: нет индекса или запрос отклонён
        return {"used": False, "status": "unavailable", "detail": "обращения не было"}
    view = report.model_dump(exclude_none=True, exclude={"name", "args", "tools"})
    if report.tools:  # сверх контракта (§9 разрешает): итог каждого инструмента — что вызвано и что ушло наружу
        view["tools"] = [t.model_dump(exclude_none=True, exclude={"tools"}) for t in report.tools]
    return view


def _origin(chunk: Chunk) -> dict[str, Any]:
    """Откуда фрагмент. У внешнего doc_id — заголовок статьи, url — ссылка на её ревизию."""
    source = str(chunk.meta.get("source_path", chunk.doc_id))
    if chunk.origin == "external":
        return {"doc_id": str(chunk.meta.get("doc_title") or source), "source_type": "external", "url": source}
    return {"doc_id": contract_doc_id(source), "source_type": "local", "url": None}


def retrieved_view(hits: list[ScoredChunk]) -> list[dict[str, Any]]:
    return [
        {
            **_origin(h.chunk),
            "rank": h.rank,
            "score": round(h.score, 5),
            "excerpt": h.chunk.text,
            # сверх контракта (§9 разрешает): точное место во внутреннем корпусе
            "chunk_id": h.chunk.chunk_id,
            "citation": h.chunk.meta.get("citation"),
        }
        for h in hits
    ]


def ask_view(answer: Answer, cfg: AppConfig, mode: Mode) -> dict[str, Any]:
    chunks = {h.chunk.chunk_id: h.chunk for h in answer.hits}
    sources = [
        {
            **_origin(chunks[c.chunk_id]),
            "excerpt": c.quote or chunks[c.chunk_id].text,
            "citation": c.citation,
            "chunk_id": c.chunk_id,
            # сверх контракта: номер [n] из текста ответа — место фрагмента в выдаче (rank в retrieved)
            "n": c.n,
        }
        for c in answer.citations
    ]
    status = STATUS[answer.status]
    if status == "answered" and not sources:  # контракт: answered — только с непустыми sources
        status = "insufficient_evidence"
    view: dict[str, Any] = {
        "status": status,
        "answer": answer.text or "",
        "sources": sources,
        "retrieved": retrieved_view(answer.hits),
        "external_source": external_status(cfg, mode, answer.external),
        # сверх контракта: причина статуса и проверки — для разбора через трейс
        "detail": {
            "core_status": answer.status,
            "reason": answer.refusal_reason,
            "checks": answer.checks,
            "route": answer.route,  # search — ответ фрагментом без LLM (режим auto)
            # сбой провайдера LLM: вид, причина без ключа API, что проверить
            "llm_error": answer.llm_error.model_dump() if answer.llm_error else None,
        },
        "trace_id": answer.trace_id,
    }
    if status == "error":
        failure = answer.llm_error
        view["error_message"] = (f"{failure.reason} — {failure.hint}" if failure
                                 else answer.refusal_reason or answer.text or "ошибка")  # fmt: skip
    return view
