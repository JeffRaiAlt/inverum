"""Нормализаторы: Document -> Document. Текст остаётся дословным (NFC, а не NFKC);
регистр, ё/е и стемминг — забота анализатора поиска, а не корпуса (stage1 §5.6)."""

from __future__ import annotations

import re
import unicodedata
from typing import Callable

from inverum.core.models import Block, BlockType, Document
from inverum.core.observability import traced

_INVISIBLE_RE = re.compile("[​‌‍⁠﻿­]")
_SPACES_RE = re.compile(r"[ \t    - ]+")
_KEEP_LINES = {BlockType.CODE, BlockType.TABLE}


def _map_text(doc: Document, fn: Callable[[str], str], *, skip: set[BlockType] = frozenset()) -> Document:
    """Применяет fn к тексту блоков, ячейкам таблиц и путям разделов."""
    blocks = []
    for b in doc.blocks:
        update: dict[str, object] = {"section_path": [fn(s) for s in b.section_path]}
        if b.type not in skip:
            update["text"] = fn(b.text)
        if b.type == BlockType.TABLE and "rows" in b.attrs:
            update["attrs"] = {**b.attrs, "rows": [[fn(c) for c in row] for row in b.attrs["rows"]]}
        blocks.append(b.model_copy(update=update))
    title = fn(doc.title) if doc.title else doc.title
    return doc.model_copy(update={"blocks": blocks, "title": title})


class UnicodeNfc:
    name = "unicode_nfc"

    @traced
    def __call__(self, doc: Document) -> Document:
        return _map_text(doc, lambda s: unicodedata.normalize("NFC", s))


class InvisibleChars:
    name = "invisible_chars"

    @traced
    def __call__(self, doc: Document) -> Document:
        return _map_text(doc, lambda s: _INVISIBLE_RE.sub("", s))


class LineBreaks:
    """Переносы строк внутри абзаца — артефакт вёрстки (PDF); в коде и таблицах сохраняются."""

    name = "line_breaks"

    @traced
    def __call__(self, doc: Document) -> Document:
        doc = _map_text(doc, lambda s: s.replace("\r\n", "\n").replace("\r", "\n"))
        return _map_text(doc, lambda s: s.replace("\n", " "), skip=_KEEP_LINES)


class Spaces:
    name = "spaces"

    @traced
    def __call__(self, doc: Document) -> Document:
        def collapse(s: str) -> str:
            return "\n".join(_SPACES_RE.sub(" ", line).strip() for line in s.split("\n")).strip()

        return _map_text(doc, collapse)


class DropEmpty:
    name = "drop_empty"

    @traced
    def __call__(self, doc: Document) -> Document:
        def keep(b: Block) -> bool:
            if b.type == BlockType.TABLE:
                return any(c.strip() for row in b.attrs.get("rows", []) for c in row)
            return bool(b.text.strip())

        return doc.model_copy(update={"blocks": [b for b in doc.blocks if keep(b)]})


# Очистка текста — всегда и в этом порядке: невидимые символы убираются до схлопывания пробелов,
# пустые блоки — последними. Поиск разделов (ingest/sections.py) идёт после неё и включается в конфиге.
CLEANERS: tuple[type, ...] = (UnicodeNfc, InvisibleChars, LineBreaks, Spaces, DropEmpty)
