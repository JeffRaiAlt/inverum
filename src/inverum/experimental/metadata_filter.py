"""ЭКСПЕРИМЕНТАЛЬНО §3: поиск только по части документов (``retrieval.filters``)."""

from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict

from inverum.core.errors import RagError
from inverum.core.interfaces import Retriever
from inverum.core.models import Chunk, ScoredChunk
from inverum.core.observability import traced


class FiltersDisabled(RagError):
    """Запрос с фильтром при выключенном режиме. Молча искать по всему корпусу нельзя: пользователь не узнает."""

    def __init__(self) -> None:
        super().__init__(
            "фильтры выключены: экспериментальный режим, включается retrieval.filters = true "
            "(в CLI — --set retrieval.filters=true), см. docs/experimental.md"
        )


class SearchFilter(BaseModel):
    """Фильтр по метаданным (stage2 §1.4): применяется в каждом ретривере до слияния выдач.
    Условия внутри поля — «или», между полями — «и». Пустой фильтр пропускает всё; регистр не важен."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    paths: list[str] = []  # шаблоны пути файла от корня данных: «A-HR-*», «Кадры/*», «*.pdf»
    doc_ids: list[str] = []  # имя файла без расширения («A-HR-001», как doc_id контракта) или внутренний doc_id
    formats: list[str] = []  # расширения без точки: docx, pdf

    def is_empty(self) -> bool:
        return not (self.paths or self.doc_ids or self.formats)

    def matches(self, chunk: Chunk) -> bool:
        path = str(chunk.meta.get("source_path", chunk.doc_id)).replace("\\", "/").lower()
        name = PurePosixPath(path)
        if self.paths and not any(fnmatchcase(path, p.replace("\\", "/").lower()) for p in self.paths):
            return False
        ids = {d.lower() for d in self.doc_ids}
        if ids and name.stem not in ids and chunk.doc_id.lower() not in ids:
            return False
        formats = {f.lower().lstrip(".") for f in self.formats}
        return not formats or name.suffix.lstrip(".") in formats


class FilteredRetriever:
    """Декоратор BM25 или dense на один запрос: пропускает только фрагменты, подходящие под фильтр.

    Стоит до слияния, поэтому кандидаты набираются из подходящих документов, а не обрезаются в конце.
    Берёт у ретривера полный список (``corpus_size``): оба индекса и так оценивают весь корпус.
    """

    def __init__(self, base: Retriever, filters: SearchFilter, corpus_size: int) -> None:
        self.base = base
        self.filters = filters
        self.corpus_size = corpus_size
        self.name = base.name

    @traced
    def retrieve(self, query: str, k: int = 4) -> list[ScoredChunk]:
        hits = [h for h in self.base.retrieve(query, self.corpus_size) if self.filters.matches(h.chunk)]
        return [h.model_copy(update={"rank": i}) for i, h in enumerate(hits[:k], start=1)]
