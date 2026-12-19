"""Анализатор для BM25 (и запроса, и корпуса — один и тот же).

Базовые правила: lowercase, ё→е, токены с цифрами, точками и дефисами сохраняются целиком
(«3.2.1», «123-п», «57580.1-2017») и дополнительно разбиваются на части; слова — Snowball-стеммер.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

import Stemmer

from inverum.core.hashing import stable_hash

ANALYZER_VERSION = "1"
TOKEN_RE = re.compile(r"\w+(?:[.\-/]\w+)*", re.UNICODE)
_PART_RE = re.compile(r"\w+", re.UNICODE)
_CYRILLIC_RE = re.compile(r"[а-я]")


def fold(text: str) -> str:
    """Единый вид для сравнения. Длина строки не меняется: позиции терминов верны и для исходного текста."""
    return text.lower().replace("ё", "е")


@dataclass(frozen=True)
class Term:
    """Термин анализатора и место в исходном тексте, откуда он взят (для подсветки)."""

    text: str
    start: int
    end: int


class Analyzer:
    def __init__(self, stemmer: str = "snowball_ru") -> None:
        self.stemmer_name = stemmer
        self._ru = Stemmer.Stemmer("russian") if stemmer == "snowball_ru" else None
        self._en = Stemmer.Stemmer("english") if stemmer == "snowball_ru" else None

    def fingerprint(self) -> str:
        """Входит в index_manifest: запрос должен токенизироваться так же, как корпус."""
        return stable_hash({"version": ANALYZER_VERSION, "stemmer": self.stemmer_name})

    def stem(self, word: str) -> str:
        if self._ru is None or any(ch.isdigit() for ch in word):
            return word
        stemmer = self._ru if _CYRILLIC_RE.search(word) else self._en
        return stemmer.stemWord(word)

    def terms(self, text: str) -> Iterator[Term]:
        """Все термины с позициями в исходном тексте."""
        text = fold(text)
        for match in TOKEN_RE.finditer(text):
            token = match.group()
            parts = list(_PART_RE.finditer(token))
            if len(parts) > 1:
                yield Term(token, match.start(), match.end())  # составной токен целиком: «3.2.1», «123-п»
            for p in parts:
                yield Term(self.stem(p.group()), match.start() + p.start(), match.start() + p.end())

    def tokenize(self, text: str) -> list[str]:
        return [t.text for t in self.terms(text)]
