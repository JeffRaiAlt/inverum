"""Аргументы ``WikipediaTool``: термины из вопроса для поиска статей. Извлекаются правилами.

Правила, а не LLM, потому что наружу уходит свободный текст: белый список терминов надёжнее модели.

Принцип — белый список: наружу уходят только термины, которые правила узнали явно, а не весь вопрос.
1. Вырезается чувствительное: e-mail, телефоны, адреса сайтов, ФИО с инициалами, названия организаций, ``denylist``.
2. Термины ищутся в вопросительных предложениях. Нет там — в предложениях перед ними, от ближнего к дальнему.
3. Термин — закон или ГОСТ с номером, текст в «кавычках», название латиницей, аббревиатура кириллицей.
4. Терминов нет — предмет вопроса «что такое X».
5. Нет и его — наружу не уходит ничего.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from razdel import sentenize

from inverum.core.models import ScoredChunk
from inverum.core.observability import traced

_INITIALS = r"[А-ЯЁ]\.\s?(?:[А-ЯЁ]\.)?"
_SURNAME = r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?"
_SENSITIVE = [
    re.compile(p)
    for p in (
        r"\S+@\S+",
        r"(?:https?://|www\.)\S+",
        r"\b[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)+\b",  # домен, IP-адрес, имя файла, версия
        r"\+?\d[\d\s()-]{8,}\d",
        rf"\b{_SURNAME}\s+{_INITIALS}",
        rf"\b{_INITIALS}\s?{_SURNAME}",
        r"(?i:\b(?:ООО|ОАО|ПАО|ЗАО|АО|организаци\w*|компани\w*|банк\w*|групп\w*))\s+[«\"][^»\"]*[»\"]",
    )
]
_LAW_RE = re.compile(r"\b\d{1,4}-ФЗ\b|\bГОСТ(?:\s+Р)?(?:\s+ИСО)?\s+\d[\d.-]*\d")
_QUOTED_RE = re.compile(r"[«\"]([^»\"]{2,80})[»\"]")
# Слово латиницей. Код с номером через разделитель (A-HR-001, SRV_12) — внутреннее обозначение, не термин.
_LATIN_WORD = r"(?<![\w-])(?![A-Za-z]+(?:[-_][A-Za-z]+)*[-_]\d)[A-Za-z][A-Za-z0-9+#-]+(?![\w-])"
_TERM_RE = re.compile(rf"{_LATIN_WORD}(?:\s+{_LATIN_WORD})*|(?<![\w-])[А-ЯЁ]{{2,6}}(?![\w-])")
_DEFINITION_RE = re.compile(
    r"\b(?:что такое|что означает|что значит|что представляет собой|кто такой|кто такая|кто такие)\s+"
    r"((?:[а-яё-]+\s*){1,4})(?=[?.,;:]|$)",
    re.IGNORECASE,
)


class TermExtractor:
    """Вопрос -> поисковые запросы для Википедии; пусто — не отправлять ничего."""

    def __init__(self, max_queries: int = 2, denylist: Sequence[str] = ()) -> None:
        self.max_queries = max_queries
        words = [re.escape(w) for w in denylist if w.strip()]
        self._deny = re.compile(rf"(?<!\w)(?:{'|'.join(words)})\w*", re.IGNORECASE) if words else None

    @traced
    def extract(self, question: str, hits: Sequence[ScoredChunk]) -> list[str]:
        """Найденные фрагменты не нужны: наружу уходят только термины из самого вопроса."""
        sentences = [s.text for s in sentenize(self.mask(question))]
        asked = [s for s in sentences if s.rstrip().endswith("?")] or sentences[-1:]
        before = [s for s in reversed(sentences) if s not in asked]
        for group in (asked, *([s] for s in before)):
            terms = list(dict.fromkeys(t for s in group for t in self._terms(s)))
            if terms:
                return terms[: self.max_queries]
        return [m[1].strip() for s in asked if (m := _DEFINITION_RE.search(s)) and m[1].islower()][: self.max_queries]

    def mask(self, text: str) -> str:
        """Текст без того, что не уходит наружу никогда: почта, телефоны, ФИО, организации, ``denylist``."""
        for pattern in (*_SENSITIVE, self._deny):
            if pattern is not None:
                text = pattern.sub(" ", text)
        return text

    @staticmethod
    def _terms(sentence: str) -> list[str]:
        quoted = [q.strip() for q in _QUOTED_RE.findall(sentence) if q.strip()]
        laws = _LAW_RE.findall(sentence)
        if laws:  # номер и название закона — один запрос: «152-ФЗ О персональных данных»
            return [" ".join([laws[0], *quoted[:1]]), *laws[1:]]
        if sentence.upper() == sentence:  # вопрос КАПСОМ: аббревиатуру от обычного слова не отличить
            return quoted
        return quoted + _TERM_RE.findall(_QUOTED_RE.sub(" ", sentence))
