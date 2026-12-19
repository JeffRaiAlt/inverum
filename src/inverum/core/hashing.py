"""Хэши и идентификаторы."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def stable_hash(obj: Any, length: int = 12) -> str:
    """Хэш JSON-представления с сортировкой ключей: одинаковые входы — одинаковый id."""
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:length]


_SLUG_RE = re.compile(r"[^\w]+", re.UNICODE)


def make_doc_id(rel_path: str, sha256: str) -> str:
    """Читаемый и уникальный id: «slug-имени__первые-12-символов-sha256»."""
    stem = Path(rel_path).stem.lower()
    slug = _SLUG_RE.sub("-", stem).strip("-")[:40] or "doc"
    return f"{slug}__{sha256[:12]}"
