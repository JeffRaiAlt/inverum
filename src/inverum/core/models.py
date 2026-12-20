"""Модели данных ядра: документ (IR), корпус, результаты поиска и ответа.

Модель документа плоская: список блоков в порядке чтения, структура разделов
выражена через ``section_path`` у каждого блока (stage1 §0).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class BlockType(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    FIGURE = "figure"
    CAPTION = "caption"
    CODE = "code"
    FOOTNOTE = "footnote"
    UNKNOWN = "unknown"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Block(_Frozen):
    block_id: str
    type: BlockType
    text: str
    section_path: list[str] = []
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    attrs: dict[str, Any] = {}  # level, ordered, rows (таблица), style …


class Document(_Frozen):
    doc_id: str
    source_path: str  # путь относительно корня источника
    sha256: str
    title: str | None = None
    blocks: list[Block] = []
    meta: dict[str, Any] = {}  # автор, даты, страницы, парсер


class Chunk(_Frozen):
    chunk_id: str  # f"{doc_id}:c{seq:04d}"
    doc_id: str
    seq: int
    text: str  # что показываем и цитируем
    context: str  # «Документ: … Раздел: …» — отдельно от text
    section_path: list[str] = []
    pages: list[int] = []
    block_ids: list[str] = []
    content_hash: str
    origin: Literal["local", "external"] = "local"  # external — фрагмент внешнего источника
    meta: dict[str, Any] = {}  # source_path, citation, content_types, tokens, prev_id, next_id


class ScoredChunk(_Frozen):
    chunk: Chunk
    score: float
    rank: int  # 1-based
    retriever: str
    ranks: dict[str, int] = {}  # для гибрида: ранг чанка у каждого ретривера


class Citation(_Frozen):
    n: int
    chunk_id: str
    doc_id: str
    citation: str  # «Регламент SSL, 3.2. Настройка SSL, с. 5–6»
    quote: str | None = None
    source_path: str


Mode = Literal["local_only", "local_plus_external"]
ExternalStatus = Literal["ok", "disabled", "unavailable", "timeout", "error"]  # значения контракта


class ExternalReport(_Frozen):
    """Чем закончилось обращение к внешним инструментам: общий итог и, в ``tools``, итог каждого."""

    status: ExternalStatus
    used: bool = False  # внешние фрагменты дошли до ответа
    detail: str | None = None
    name: str | None = None  # инструмент; у общего итога — None
    args: dict[str, Any] | None = None  # что ушло наружу; None — обращения не было
    tools: list["ExternalReport"] = []


AnswerStatus = Literal["answered", "refused", "degraded", "error"]
RefusalReason = Literal["no_relevant_context", "low_relevance", "not_in_sources", "llm_unavailable", "llm_bad_output"]


class LLMFailure(_Frozen):
    """Почему LLM не ответила: вид сбоя, причина от провайдера (без ключа API) и что проверить."""

    kind: str  # inverum.core.errors.LLMErrorKind
    reason: str
    hint: str


class Answer(_Frozen):
    status: AnswerStatus
    text: str | None = None
    refusal_reason: RefusalReason | None = None
    citations: list[Citation] = []
    hits: list[ScoredChunk] = []  # что найдено; показывается всегда, в т.ч. при отказе
    checks: dict[str, str] = {}  # имя валидатора -> ok | fail: причина
    route: Literal["llm", "search"] = "llm"  # search — только экспериментальный режим auto
    external: ExternalReport | None = None  # None — наружу не обращались
    llm_error: LLMFailure | None = None  # сбой провайдера LLM: показывается пользователю в чате
    trace_id: str
    timings_ms: dict[str, int] = Field(default_factory=dict)


TriageStatus = Literal["keep", "duplicate", "skip", "quarantine", "drop", "failed"]


class TriageDecision(_Frozen):
    """Решение отбора по одному файлу (docs/triage.md §3). В индекс попадает только ``keep``."""

    rel_path: str
    sha256: str
    status: TriageStatus
    rule: str  # id правила, "manual", "ingest" или "default"
    reason: str
    group: str | None = None  # G0001 …
    details: dict[str, Any] = {}  # name_sim, content_sim, duplicate_of, decision_stale …


def embed_text(chunk: Chunk, template: str) -> str:
    """Текст для эмбеддинга и BM25: собирается по шаблону, на диске не хранится (stage1 §6.4)."""
    return template.format(context=chunk.context, text=chunk.text)
