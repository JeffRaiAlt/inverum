"""Инварианты корпуса (уровень 0, без моделей): проверяются при каждой сборке."""

from __future__ import annotations

from collections import Counter
from typing import Any

from inverum.core.models import Chunk, Document


def check_corpus(documents: list[Document], chunks: list[Chunk], max_tokens: int, min_tokens: int) -> dict[str, Any]:
    ids = [c.chunk_id for c in chunks]
    by_id = {c.chunk_id: c for c in chunks}
    per_doc: dict[str, int] = {}
    for c in chunks:
        per_doc[c.doc_id] = per_doc.get(c.doc_id, 0) + 1

    broken_links = [
        c.chunk_id
        for c in chunks
        if (c.meta.get("next_id") and by_id.get(c.meta["next_id"], c).meta.get("prev_id") != c.chunk_id)
    ]
    over_limit = [c.chunk_id for c in chunks if c.meta.get("tokens", {}).get("embed", 0) > max_tokens]
    small = [c.chunk_id for c in chunks if c.meta.get("tokens", {}).get("text", 0) < min_tokens]
    hashes = [c.content_hash for c in chunks]

    errors = {
        "duplicate_chunk_ids": sorted(i for i, n in Counter(ids).items() if n > 1),
        "empty_chunks": [c.chunk_id for c in chunks if not c.text.strip()],
        "over_max_tokens": over_limit,
        "broken_prev_next": broken_links,
    }
    warnings = {
        "documents_without_chunks": [d.source_path for d in documents if per_doc.get(d.doc_id, 0) == 0],
        "documents_without_headings": [
            d.source_path for d in documents if not any(b.type == "heading" for b in d.blocks)
        ],
    }
    return {
        "ok": not any(errors.values()),
        "errors": errors,
        "warnings": warnings,
        "stats": {
            "documents": len(documents),
            "chunks": len(chunks),
            "small_chunks_share": round(len(small) / len(chunks), 3) if chunks else 0.0,
            "duplicate_text_share": round(1 - len(set(hashes)) / len(hashes), 3) if hashes else 0.0,
        },
    }
