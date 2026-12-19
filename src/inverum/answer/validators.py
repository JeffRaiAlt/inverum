"""Детерминированные проверки ответа (stage2 §4.5): структура, существование ссылок, цитата — из своего источника.

Каждая проверка возвращает ``"ok"`` или ``"fail: причина"``; результат попадает в ``Answer.checks``.
Запускаются все проверки из ``VALIDATORS``, всегда: они дешёвые и статус ответа не меняют, а оценка опирается
на ``citations_exist`` (``valid_citations_rate``). Новая проверка — функция в ``VALIDATORS``, настройки нет.
"""

from __future__ import annotations

import re
from typing import Callable, Mapping

from inverum.answer.payload import AnswerPayload
from inverum.core.observability import traced

_REF_RE = re.compile(r"\[(\d+)\]")

# проверка получает ответ модели и тексты переданных источников по их номерам [n]
Validator = Callable[[AnswerPayload, Mapping[int, str]], str]
MIN_QUOTE_CHARS = 15  # короткая цитата («5 дней») встречается во многих источниках — по ней номер не проверить


def cited_numbers(text: str) -> list[int]:
    return [int(n) for n in _REF_RE.findall(text)]


def _norm(text: str) -> str:
    """Для сравнения цитаты с источником: регистр, «ё» и знаки препинания не важны."""
    return " ".join(re.sub(r"[^\w]+", " ", text.lower().replace("ё", "е")).split())


def misplaced_quotes(payload: AnswerPayload, sources: Mapping[int, str]) -> list[tuple[int, int, str]]:
    """Цитаты под чужим номером: (указанный номер, номер источника, где цитата есть на самом деле, цитата).

    Модель иногда нумерует ссылки по порядку упоминания ([1], [2], [3]…), а не номерами источников.
    Цитата, которой нет ни в одном источнике (пересказ), сюда не попадает: номер по ней не проверить."""
    texts = {n: _norm(t) for n, t in sources.items()}
    out = []
    for c in payload.citations:
        quote = _norm(c.quote or "")
        if len(quote) < MIN_QUOTE_CHARS or quote in texts.get(c.source, ""):
            continue
        actual = next((n for n, t in sorted(texts.items()) if quote in t), None)
        if actual is not None:
            out.append((c.source, actual, c.quote or ""))
    return out


@traced
def check_schema(payload: AnswerPayload, sources: Mapping[int, str]) -> str:
    if payload.answerable and not (payload.answer or "").strip():
        return "fail: answerable=true, но ответ пустой"
    return "ok"


@traced
def check_citations_exist(payload: AnswerPayload, sources: Mapping[int, str]) -> str:
    if not payload.answerable:
        return "ok"
    in_text = cited_numbers(payload.answer or "")
    if not in_text and not payload.citations:
        return "fail: в ответе нет ни одной ссылки [n]"
    unknown = sorted({n for n in in_text + [c.source for c in payload.citations] if n not in sources})
    if unknown:
        return f"fail: ссылки на несуществующие источники {unknown}"
    return "ok"


@traced
def check_quotes_in_sources(payload: AnswerPayload, sources: Mapping[int, str]) -> str:
    """Цитата стоит под номером того источника, из которого взята."""
    if not payload.answerable:
        return "ok"
    wrong = misplaced_quotes(payload, sources)
    if wrong:
        return "fail: " + "; ".join(f"цитата из [{actual}] указана как [{given}]" for given, actual, _ in wrong)
    return "ok"


VALIDATORS: dict[str, Validator] = {
    "schema": check_schema,
    "citations_exist": check_citations_exist,
    "quotes_in_sources": check_quotes_in_sources,
}
