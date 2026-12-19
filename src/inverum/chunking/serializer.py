"""Превращение структурных блоков в текст чанка (stage1 §6.3)."""

from __future__ import annotations

from itertools import zip_longest

from inverum.core.models import Block, BlockType


def table_rows_as_records(rows: list[list[str]]) -> list[str]:
    """``row_records``: каждая строка самодостаточна — «Параметр: Таймаут; Значение: 30 с»."""
    if len(rows) < 2:
        return [" | ".join(c for c in row if c) for row in rows]
    header = rows[0]
    records = []
    for row in rows[1:]:
        parts = []
        for name, value in zip_longest(header, row, fillvalue=""):
            if not value:
                continue
            parts.append(f"{name}: {value}" if name and name != value else value)
        if parts:
            records.append("; ".join(parts))
    return records


def serialize_block(block: Block) -> str:
    if block.type == BlockType.LIST_ITEM:
        indent = "  " * int(block.attrs.get("level", 0))
        return f"{indent}- {block.text}"
    if block.type == BlockType.TABLE and block.attrs.get("rows"):
        return "\n".join(table_rows_as_records(block.attrs["rows"]))
    return block.text
