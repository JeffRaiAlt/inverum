"""Небольшие текстовые утилиты, общие для подпакетов."""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class RegexTokenCounter:
    """Простой счётчик токенов: для тестов и embedder-ов без своего токенизатора."""

    def count(self, text: str) -> int:
        return len(_TOKEN_RE.findall(text))


def normalize_for_match(text: str) -> str:
    """Форма для сравнения цитат: NFC, регистр, ё→е, пробелы схлопнуты."""
    text = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    return " ".join(text.split())
