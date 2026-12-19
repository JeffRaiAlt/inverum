"""Аргументы внешнего инструмента: LLM находит цитаты, код проверяет привязку и разбирает значения.

LLM не даёт значения, только дословные цитаты из вопроса или найденного фрагмента. Код проверяет, что цитата
там действительно есть, и сам получает из неё значение: дату, сумму, вариант из списка. Не нашлась цитата
или из неё не разбирается значение — инструмент не вызывается, причина начинается с ``GROUNDING``.
Модель может ошибиться, но не может незаметно выдумать аргумент.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, Literal, Protocol

from inverum.core.interfaces import TOOL_FRAGMENTS, GenParams, LLMClient, Message
from inverum.core.models import ScoredChunk
from inverum.core.observability import get_logger, traced
from inverum.core.text import normalize_for_match

log = get_logger(__name__)

GROUNDING = "проверка привязки"  # префикс причины: модель дала аргумент, которого нет в тексте
FRAGMENTS = TOOL_FRAGMENTS  # сколько локальных фрагментов видит модель


class Prompt(Protocol):
    """Промпт извлечения аргументов (``answer.prompts.PromptTemplate``; связывает ``pipeline``)."""

    id: str

    def render_vars(self, **context: object) -> list[Message]: ...


Kind = Literal["date", "amount", "choice"]


@dataclass(frozen=True)
class ArgField:
    name: str
    kind: Kind
    hint: str  # для модели: что это за значение
    required: bool = True
    choices: Mapping[str, Sequence[str]] = field(default_factory=dict)  # choice: значение -> как пишут в тексте


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str  # для модели: когда инструмент нужен
    fields: tuple[ArgField, ...]


@dataclass(frozen=True)
class Extraction:
    values: dict[str, Any] | None  # None — не вызывать
    detail: str | None = None
    quotes: dict[str, str | None] = field(default_factory=dict)


def schema(spec: ToolSpec) -> dict[str, Any]:
    """JSON Schema ответа модели: needed и по цитате на каждый аргумент."""
    arg = {
        "type": "object",
        "additionalProperties": False,
        "required": ["quote", "fragment"],
        "properties": {"quote": {"type": ["string", "null"]}, "fragment": {"type": ["integer", "null"]}},
    }
    names = [f.name for f in spec.fields]
    fields = {
        "type": "object",
        "additionalProperties": False,
        "required": names,
        "properties": dict.fromkeys(names, arg),
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["needed", "fields"],
        "properties": {"needed": {"type": "boolean"}, "fields": fields},
    }


class LLMArgsExtractor:
    """Аргументы инструмента по описанию ``spec``: LLM возвращает цитаты, код проверяет их и разбирает значения."""

    def __init__(
        self,
        llm: LLMClient,
        prompt: Prompt,
        spec: ToolSpec,
        today: Callable[[], date] = date.today,
        max_tokens: int = 400,
    ) -> None:
        self.llm = llm
        self.prompt = prompt
        self.spec = spec
        self.schema = schema(spec)  # spec не меняется — схема ответа модели тоже
        self.today = today
        self.max_tokens = max_tokens

    @traced
    def extract(self, question: str, hits: Sequence[ScoredChunk]) -> Extraction:
        spec = self.spec
        today = self.today()
        local = [h for h in hits if h.chunk.origin == "local"][:FRAGMENTS]
        fragments = [
            {"n": i, "citation": h.chunk.meta.get("citation") or h.chunk.chunk_id, "text": h.chunk.text}
            for i, h in enumerate(local, 1)
        ]
        messages = self.prompt.render_vars(
            tool=spec, question=question, fragments=fragments, today=today.strftime("%d.%m.%Y")
        )
        params = GenParams(temperature=0.0, max_tokens=self.max_tokens, json_schema=self.schema)
        try:
            reply = json.loads(_json_part(self.llm.complete(messages, params).text))
            needed, raw = bool(reply["needed"]), dict(reply["fields"])
        except Exception as e:  # LLM недоступна или ответила не по схеме: инструмент просто не вызывается
            log.warning("tool_args_failed", tool=spec.name, reason=f"{type(e).__name__}: {e}")
            return Extraction(None, f"аргументы не получены: {type(e).__name__}")
        quotes = {f.name: _quote(raw.get(f.name)) for f in spec.fields}
        if not needed:
            return Extraction(None, "по вопросу инструмент не нужен", quotes)
        values: dict[str, Any] = {}
        for f in spec.fields:
            item = raw.get(f.name) or {}
            quote = quotes[f.name]
            if quote is None:
                if f.required:
                    return Extraction(None, f"в вопросе нет значения «{f.name}»", quotes)
                values[f.name] = None
                continue
            text = _source_text(question, fragments, item.get("fragment"))
            if text is None or not _contains(text, quote):
                where = "в вопросе" if item.get("fragment") is None else f"во фрагменте {item.get('fragment')}"
                return Extraction(None, f"{GROUNDING}: цитата «{quote}» не найдена {where}", quotes)
            value = parse(f, quote, today)
            if value is None:
                return Extraction(None, f"{GROUNDING}: из «{quote}» не получить значение «{f.name}»", quotes)
            values[f.name] = value
        return Extraction(values, None, quotes)


@traced
def ground(spec: ToolSpec, quotes: Mapping[str, Any], sources: Sequence[str], today: date) -> Extraction:
    """Проверка привязки цитат, которые модель дала без номера источника (вызов инструмента через LangChain, §8).
    Цитата даты и суммы должна дословно стоять в вопросе или в одном из фрагментов (``sources``). У варианта
    из списка модель часто меняет форму слова («юань» вместо «юаней»): там достаточно, чтобы в тексте стояло
    любое название того же варианта. Значение, как и в ``extract``, получает код, а не модель."""
    clean = {f.name: _quote({"quote": quotes.get(f.name)}) for f in spec.fields}
    values: dict[str, Any] = {}
    for f in spec.fields:
        quote = clean[f.name]
        if quote is None:
            if f.required:
                return Extraction(None, f"в вопросе нет значения «{f.name}»", clean)
            values[f.name] = None
            continue
        value = parse(f, quote, today)
        if value is None:
            return Extraction(None, f"{GROUNDING}: из «{quote}» не получить значение «{f.name}»", clean)
        names = [value, *f.choices[value]] if f.kind == "choice" else [quote]
        if not any(_contains(text, name) for text in sources for name in names):
            return Extraction(None, f"{GROUNDING}: «{quote}» нет ни в вопросе, ни во фрагментах", clean)
        values[f.name] = value
    return Extraction(values, None, clean)


@traced
def parse(f: ArgField, quote: str, today: date) -> Any:
    if f.kind == "date":
        return parse_date(quote, today)
    if f.kind == "amount":
        return parse_amount(quote)
    return parse_choice(quote, f.choices)


# ---------- разбор значений: общие правила, без предметных ----------

_MONTH_RE = (
    r"(январ[ья]|феврал[ья]|марта?|апрел[ья]|ма[йя]|июн[ья]|июл[ья]|августа?"
    r"|сентябр[ья]|октябр[ья]|ноябр[ья]|декабр[ья])"
)
_DATE_PATTERNS = [
    re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})\b"),
    re.compile(r"\b(?P<d>\d{1,2})[./](?P<m>\d{1,2})(?:[./](?P<y>\d{4}|\d{2}))?\b"),
    re.compile(rf"\b(?P<d>\d{{1,2}})\s+(?P<mn>{_MONTH_RE})(?:\s+(?P<y>\d{{4}}))?", re.IGNORECASE),
]
_RELATIVE = {"позавчера": 2, "вчера": 1, "сегодня": 0}


@traced
def parse_date(quote: str, today: date) -> date | None:
    """Ровно одна дата в цитате. Без года — текущий, а если дата так оказалась позже завтра, то прошлый."""
    low = quote.lower()
    relative = [w for w in _RELATIVE if re.search(rf"\b{w}\b", low)]
    found: list[date] = []
    taken: list[tuple[int, int]] = []
    for pattern in _DATE_PATTERNS:
        for m in pattern.finditer(quote):
            if any(s < m.end() and m.start() < e for s, e in taken):
                continue
            taken.append(m.span())
            parsed = _date_of(m, today)
            if parsed is None:
                return None  # «31.02.2026» — несуществующая дата
            found.append(parsed)
    if len(found) + len(relative) != 1:
        return None
    return found[0] if found else today - timedelta(days=_RELATIVE[relative[0]])


def _date_of(m: re.Match[str], today: date) -> date | None:
    groups = m.groupdict()
    month = int(groups["m"]) if groups.get("m") else _month(groups["mn"])
    year = groups.get("y")
    try:
        if year:
            return date(int(year) + (2000 if len(year) == 2 else 0), month, int(groups["d"]))
        candidate = date(today.year, month, int(groups["d"]))
    except ValueError:
        return None
    return candidate if candidate <= today + timedelta(days=1) else candidate.replace(year=today.year - 1)


def _month(name: str) -> int:
    low = name.lower()
    stems = ["январ", "феврал", "март", "апрел", "ма", "июн", "июл", "август", "сентябр", "октябр", "ноябр", "декабр"]
    return next(i for i, s in enumerate(stems, 1) if low.startswith(s) and (s != "ма" or low[:3] in ("май", "мая")))


_THOUSANDS = "[ \u00a0\u202f]"  # разделители разрядов: пробел, неразрывный, узкий неразрывный
_NUMBER_RE = re.compile(rf"\d{{1,3}}(?:{_THOUSANDS}\d{{3}})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?")
_SCALE = {"тыс": Decimal(1000), "млн": Decimal(1_000_000)}


@traced
def parse_amount(quote: str) -> Decimal | None:
    """Ровно одно число в цитате; «2 000», «2000,50», «1,5 тыс.». Дата в цитате — не сумма."""
    if any(p.search(quote) for p in _DATE_PATTERNS[:2]):
        return None
    numbers = list(_NUMBER_RE.finditer(quote))
    if len(numbers) != 1:
        return None
    raw = re.sub(_THOUSANDS, "", numbers[0].group(0)).replace(",", ".")
    try:
        value = Decimal(raw)
    except InvalidOperation:
        return None
    tail = quote[numbers[0].end() :].strip().lower()
    for word, scale in _SCALE.items():
        if tail.startswith(word):
            value *= scale
    return value if value > 0 else None


@traced
def parse_choice(quote: str, choices: Mapping[str, Sequence[str]]) -> str | None:
    """Код варианта, названного в цитате: «2 000 юаней» -> "CNY".
    ``choices``: код -> как его пишут в тексте, например {"CNY": ["юань", "юаня", "юаней"]}.
    Подходит сам код или любое его название, если оно стоит в цитате отдельным словом
    (регистр и «ё» не важны). ``None``, если не подошёл ни один вариант («тенге»)
    или подошли два («долларов и юаней»): угадывать нельзя.
    """
    text = f" {_norm(quote)} "
    hits = {
        value
        for value, names in choices.items()
        for name in [value, *names]
        if re.search(rf"(?<!\w){re.escape(_norm(name))}(?!\w)", text)
    }
    return hits.pop() if len(hits) == 1 else None


# ---------- проверка цитаты ----------

_DASHES = str.maketrans({"—": "-", "–": "-", "‑": "-", "«": '"', "»": '"', "“": '"', "”": '"', "„": '"'})


def _norm(text: str) -> str:
    return normalize_for_match(text.translate(_DASHES))


@traced
def _contains(text: str, quote: str) -> bool:
    return bool(quote.strip()) and _norm(quote) in _norm(text)


def _source_text(question: str, fragments: list[dict[str, Any]], n: Any) -> str | None:
    if n is None:
        return question
    return next((f["text"] for f in fragments if f["n"] == n), None)


def _quote(item: Any) -> str | None:
    quote = (item or {}).get("quote") if isinstance(item, dict) else None
    return quote.strip() or None if isinstance(quote, str) else None


def _json_part(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start >= 0 and end > start else text
