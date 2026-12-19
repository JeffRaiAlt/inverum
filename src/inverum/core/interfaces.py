"""Интерфейсы компонентов. Реализации живут в соседних подпакетах и не знают друг о друге."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Protocol, Sequence

import numpy as np

from inverum.core.models import Chunk, Document, ExternalStatus, ScoredChunk


@dataclass(frozen=True)
class RawSource:
    """Файл из источника: откуда взять байты и как его идентифицировать."""

    path: Path
    rel_path: str
    sha256: str
    size: int
    modified_at: str


class Connector(Protocol):
    def list_sources(self) -> Iterator[RawSource]: ...

    def count(self, limit: int) -> tuple[int, bool]: ...  # сколько файлов возьмёт, без чтения; обойдено ли всё


class Parser(Protocol):
    name: str

    def parse(self, source: RawSource) -> Document: ...


class Normalizer(Protocol):
    name: str

    def __call__(self, doc: Document) -> Document: ...


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class Chunker(Protocol):
    name: str

    def chunk(self, doc: Document) -> list[Chunk]: ...


EmbedKind = Literal["query", "passage"]


class Embedder(Protocol):
    model_id: str
    revision: str | None
    dim: int
    max_tokens: int

    def embed(self, texts: Sequence[str], kind: EmbedKind) -> np.ndarray: ...

    def token_counter(self) -> TokenCounter: ...


class VectorIndex(Protocol):
    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None: ...

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]: ...

    def save(self, path: Path) -> None: ...


class LexicalIndex(Protocol):
    def build(self, ids: Sequence[str], texts: Sequence[str]) -> None: ...

    def search(self, query: str, k: int) -> list[tuple[str, float]]: ...

    def save(self, path: Path) -> None: ...


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int = 4) -> list[ScoredChunk]: ...


class Reranker(Protocol):
    """Переоценивает кандидатов парой «вопрос — фрагмент» (stage2 §2). ``score`` результата — вероятность
    релевантности в [0, 1]: на ней держится порог отказа до LLM."""

    name: str

    def rerank(self, query: str, candidates: Sequence[ScoredChunk], top_k: int) -> list[ScoredChunk]: ...


# ---------- внешний источник ----------


@dataclass(frozen=True)
class ExternalResult:
    status: ExternalStatus
    chunks: list[Chunk] = field(default_factory=list)  # origin = "external"
    detail: str | None = None


@dataclass(frozen=True)
class ToolPlan:
    """Что инструмент отправит наружу (``args``) или почему не отправит ничего (``detail``)."""

    args: dict[str, Any] | None
    detail: str | None = None
    sent: dict[str, Any] | None = None  # что реально уйдёт наружу, если это не все args (у курса ЦБ — одна дата)


TOOL_FRAGMENTS = 3  # сколько лучших локальных фрагментов видит модель, когда решает про инструменты


@dataclass(frozen=True)
class Route:
    """Инструмент для модели, которая сама решает, что вызвать (LangChain ``bind_tools``): описание функции
    и перевод её аргументов в ``ToolPlan`` с проверкой. Строит модуль инструмента, связывает ``pipeline``."""

    name: str
    schema: dict[str, Any]  # функция в формате OpenAI tools: имя, когда нужна, аргументы
    to_plan: Callable[[Mapping[str, Any], str, Sequence[str]], ToolPlan]  # аргументы модели, вопрос, фрагменты


def function_schema(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    """Функция в формате OpenAI tools."""
    parameters = {"type": "object", "properties": properties, "required": required}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


class ExternalTool(Protocol):
    """Внешний инструмент: строгие аргументы из вопроса и найденного, затем вызов.

    Реализации: ``WikipediaTool`` (external/wikipedia.py), ``CbrRateTool`` (external/cbr_rate.py).
    Каждая — один класс: ``plan`` зовёт свой извлекатель аргументов, ``call`` — своё API.

    ``plan`` работает локально, без сети: наружу уходят только ``args``, и до отправки они пишутся в журнал.
    ``rerank`` — фрагменты результата нужно отбирать reranker-ом (текст статьи); вычисленный факт — нет."""

    name: str
    rerank: bool

    def plan(self, question: str, hits: Sequence[ScoredChunk]) -> ToolPlan: ...

    def call(self, args: Mapping[str, Any]) -> ExternalResult:
        """Сбой — статусом, не исключением. Фрагменты с origin = "external"."""
        ...


# ---------- LLM ----------


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class GenParams:
    temperature: float = 0.0
    max_tokens: int = 600
    seed: int | None = 42
    json_mode: bool = True
    json_schema: Mapping[str, Any] | None = None  # ответ строго по схеме (structured output); важнее json_mode


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    latency_ms: int
    finish_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


class LLMClient(Protocol):
    model: str

    def complete(self, messages: Sequence[Message], params: GenParams) -> LLMResult: ...

    def health(self) -> bool: ...


# ---------- оценка: где ответ в документе ----------


@dataclass(frozen=True)
class Locator:
    """Один способ найти место в тексте документа."""

    kind: Literal["item", "section", "title", "appendix"]  # пункт, раздел по номеру, раздел по названию, приложение
    value: str  # «7.3», «2», «Настройка OpenVPN», «1» или «Б»


@dataclass(frozen=True)
class Place:
    """Место ответа в документе. Подходит любой из ``locators``: «раздел 2 (п. 2.8)» — оба варианта."""

    doc_id: str
    label: str  # как в подсказке: «п. 7.3–7.4»; для отчёта
    locators: tuple[Locator, ...]


@dataclass(frozen=True)
class ParsedHint:
    places: list[Place]
    unparsed: list[str] = field(default_factory=list)  # текст подсказки, который не разобрался, — в отчёт


class HintParser(Protocol):
    """Разбор подсказки golden dataset «где ответ» (``evidence_hint``) в места документов.

    Подсказка — свободный текст эксперта, у каждого набора свой стиль. Поэтому разбор — подключаемая часть:
    для другого набора пишется свой класс и регистрируется в ``HINT_PARSERS`` (pipeline/factory.py).
    Поиск места в тексте (``eval.places.DocumentLines``) от формата подсказки не зависит.
    Реализации: ``DatasetAHintParser`` (eval/hints/dataset_a.py)."""

    name: str

    def parse(self, hint: str, doc_ids: Sequence[str]) -> ParsedHint:
        """``doc_ids`` — ожидаемые документы вопроса: место относится к одному из них, иначе пропускается."""
        ...
