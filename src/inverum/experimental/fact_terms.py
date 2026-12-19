"""ЭКСПЕРИМЕНТАЛЬНО §1: даты, числа и коды в BM25 (``index.analyzer.canonical``).

К обычным терминам добавляется единая запись значения, чтобы одно значение, записанное по-разному,
совпадало в запросе и в тексте:

- даты ``01.03.2024``, ``1 марта 2024 г.``, ``2024-03-01`` → ``date_2024_03_01``;
- числа ``1 000 000``, ``1000000``, ``1 млн``, ``1,5 тыс.`` → ``num_1000000``, ``num_1500``;
- коды ``№ 123-П`` → ``123п``; номер стандарта без года ``57580.1-2017`` → ``57580.1``.

Правила общие для русскоязычных текстов и не зависят от датасета.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from inverum.core.hashing import stable_hash
from inverum.index.analyzer import TOKEN_RE, Analyzer, Term, fold

_MONTHS = {
    "янв": 1, "фев": 2, "мар": 3, "апр": 4, "мая": 5, "май": 5, "мае": 5, "июн": 6,
    "июл": 7, "авг": 8, "сен": 9, "окт": 10, "ноя": 11, "дек": 12,
}  # fmt: skip
_MULTIPLIERS = {"тыс": 1_000, "млн": 1_000_000, "миллион": 1_000_000, "млрд": 1_000_000_000, "миллиард": 1_000_000_000}
_SPACE = r"[   ]"  # пробел, неразрывный и узкий неразрывный — разделители разрядов

_DATE_NUMERIC_RE = re.compile(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?![\d])")
_DATE_ISO_RE = re.compile(r"(?<![\d\-])(\d{4})-(\d{2})-(\d{2})(?![\d])")
_DATE_WORDS_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}}){_SPACE}+(янв|фев|мар|апр|ма[яйе]|июн|июл|авг|сен|окт|ноя|дек)[а-я]*\.?{_SPACE}+(\d{{4}})(?!\d)"
)
_NUMBER_RE = re.compile(
    rf"(?<![\w.,\-/])(\d{{1,3}}(?:{_SPACE}\d{{3}})+|\d+)(?:,(\d+))?"  # 1 000 000 | 1000 | 1,5
    rf"(?:{_SPACE}*(тыс|млрд|млн|миллиард|миллион)[а-я]*\.?)?"
    rf"(?![\w]|[.,]\d)"
)
_CODE_RE = re.compile(r"^(?=.*\d)(?=.*[^\W\d_])[\w]+(?:[\-/][\w]+)+$")  # 123-п, 45/2-од: и цифры, и буквы
_STANDARD_RE = re.compile(r"^(\d+(?:\.\d+)*)-(\d{4})$")  # 57580.1-2017 → номер без года


def _date_term(year: str, month: int, day: int) -> str | None:
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return f"date_{year}_{month:02d}_{day:02d}"


def _number_value(digits: str, fraction: str | None, multiplier: str | None) -> str | None:
    whole = re.sub(_SPACE, "", digits)
    grouped = whole != digits
    if not (grouped or fraction or multiplier or len(whole) >= 4):
        return None  # короткие целые («3», «30») совпадают и так, канонизировать нечего
    if fraction is not None and not multiplier:
        return f"num_{int(whole)}.{fraction.rstrip('0') or '0'}".removesuffix(".0")
    value = float(f"{whole}.{fraction}") if fraction else int(whole)
    value *= _MULTIPLIERS.get(multiplier or "", 1)
    return f"num_{round(value)}" if float(value).is_integer() or multiplier else f"num_{value}"


class FactAnalyzer(Analyzer):
    """Обычный анализатор плюс единая запись дат, чисел и кодов."""

    def fingerprint(self) -> str:
        return stable_hash({"version": "2", "stemmer": self.stemmer_name})  # другой анализатор — другой build

    def terms(self, text: str) -> Iterator[Term]:
        yield from super().terms(text)
        text = fold(text)
        for match in TOKEN_RE.finditer(text):
            yield from self._token_forms(match.group(), *match.span())
        yield from self._facts(text)

    @staticmethod
    def _token_forms(token: str, start: int, end: int) -> Iterator[Term]:
        if _CODE_RE.match(token):
            yield Term(re.sub(r"[\-/]", "", token), start, end)  # «123-п» и «123п» — один код
        standard = _STANDARD_RE.match(token)
        if standard:
            yield Term(standard.group(1), start, end)  # «ГОСТ Р 57580.1» находит «57580.1-2017»

    @staticmethod
    def _facts(text: str) -> Iterator[Term]:
        dates: list[tuple[int, int]] = []
        for m in _DATE_NUMERIC_RE.finditer(text):
            term = _date_term(m.group(3), int(m.group(2)), int(m.group(1)))
            if term:
                dates.append(m.span())
                yield Term(term, *m.span())
        for m in _DATE_ISO_RE.finditer(text):
            term = _date_term(m.group(1), int(m.group(2)), int(m.group(3)))
            if term:
                dates.append(m.span())
                yield Term(term, *m.span())
        for m in _DATE_WORDS_RE.finditer(text):
            term = _date_term(m.group(3), _MONTHS[m.group(2)], int(m.group(1)))
            if term:
                dates.append(m.span())
                yield Term(term, *m.span())
        for m in _NUMBER_RE.finditer(text):
            if any(s <= m.start() < e for s, e in dates):
                continue  # части даты — не суммы
            term = _number_value(m.group(1), m.group(2), m.group(3))
            if term:
                yield Term(term, *m.span())
