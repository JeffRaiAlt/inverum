"""Официальный курс валюты ЦБ РФ на дату и пересчёт суммы в рубли.

Устроен как ``WikipediaTool`` (реализация ``ExternalTool``):
``plan``: дату, валюту и сумму находит ``LLMArgsExtractor`` по цитатам из вопроса. Наружу уходит одна дата:
ЦБ отдаёт курсы всех валют одной таблицей, нужная выбирается здесь.
``call``: XML ЦБ; пересчёт делает код, а не LLM. Результат — вычисленный факт целиком (``rerank = False``).

API: ``GET https://www.cbr.ru/scripts/XML_daily.asp?date_req=ДД/ММ/ГГГГ``, XML в windows-1251, десятичная
запятая. Подвохи, проверенные 2026-12-15:
- на выходной ЦБ отдаёт курс, установленный на последний рабочий день (``ValCurs Date`` раньше запрошенной);
- на дату позже опубликованной молча отдаёт последний курс — такой ответ считается «курс ещё не установлен»;
- у части валют номинал 10 или 100, поэтому берётся ``VunitRate`` — курс за одну единицу.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import httpx

from inverum.core.hashing import sha1_text
from inverum.core.interfaces import ExternalResult, Route, ToolPlan, function_schema
from inverum.core.models import Chunk, ScoredChunk
from inverum.core.observability import get_logger, traced
from inverum.external.tool_args import ArgField, Extraction, LLMArgsExtractor, ToolSpec, ground

log = get_logger(__name__)

TITLE = "Курсы ЦБ РФ"
KOPECK = Decimal("0.01")


def spec(currencies: Mapping[str, Sequence[str]]) -> ToolSpec:
    """Аргументы инструмента для ``LLMArgsExtractor`` (аналог правил ``TermExtractor`` у Википедии)."""
    return ToolSpec(
        name="cbr_rate",
        description=(
            "официальный курс иностранной валюты к рублю, установленный Банком России (ЦБ РФ) на дату. "
            "Нужен, чтобы узнать курс на дату или пересчитать сумму в валюте в рубли"
        ),
        fields=(
            ArgField("date", "date", "дата, на которую нужен курс: день оплаты или операции"),
            ArgField("currency", "choice", "валюта, как она названа в вопросе", choices=currencies),
            ArgField("amount", "amount", "сумма в этой валюте, если её надо пересчитать в рубли", required=False),
        ),
    )


@dataclass(frozen=True)
class _Table:
    set_on: date  # на какую дату ЦБ установил курсы (ValCurs Date)
    rates: dict[str, tuple[Decimal, str]]  # код -> (курс за единицу, название)


class CbrRateTool:
    name = "cbr_rate"
    rerank = False  # результат — вычисленный факт, а не текст на оценку

    def __init__(
        self,
        extractor: LLMArgsExtractor,  # создан со spec(currencies)
        base_url: str = "https://www.cbr.ru/scripts/XML_daily.asp",
        timeout_s: float = 5,
        today: Callable[[], date] = date.today,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.extractor = extractor
        self.base_url = base_url
        self.today = today
        self._http = httpx.Client(timeout=timeout_s, transport=transport, headers={"User-Agent": "inverum/0.1"})
        self._cache: dict[date, _Table] = {}  # курсы прошлых дат не меняются

    # ---------- аргументы ----------

    @traced
    def plan(self, question: str, hits: Sequence[ScoredChunk]) -> ToolPlan:
        return self.plan_found(self.extractor.extract(question, hits))

    def plan_found(self, found: Extraction) -> ToolPlan:
        """План по уже проверенным значениям: от своего извлекателя (native) или от модели через LangChain."""
        if found.values is None:
            return ToolPlan(None, found.detail)
        on: date = found.values["date"]
        if on > self.today() + timedelta(days=1):
            return ToolPlan(None, f"курс на {on:%d.%m.%Y} ещё не установлен")
        amount = found.values.get("amount")
        args = {"date": on.isoformat(), "currency": found.values["currency"], "amount": str(amount) if amount else None}
        return ToolPlan(args, sent={"date_req": f"{on:%d/%m/%Y}"})

    # ---------- вызов ----------

    @traced
    def call(self, args: Mapping[str, Any]) -> ExternalResult:
        on = date.fromisoformat(args["date"])
        code = str(args["currency"])
        table = self._table(on)
        if isinstance(table, ExternalResult):
            return table
        if table.set_on > on or (table.set_on < on and on > self.today()):
            return ExternalResult("unavailable", detail=f"курс на {on:%d.%m.%Y} ещё не установлен")
        if code not in table.rates:
            return ExternalResult("error", detail=f"в таблице ЦБ нет валюты {code}")
        rate, title = table.rates[code]
        amount = Decimal(args["amount"]) if args.get("amount") else None
        return ExternalResult("ok", [self._chunk(on, table.set_on, code, title, rate, amount)])

    @traced
    def rate(self, on: date, code: str, amount: Decimal | None = None) -> ExternalResult:
        """Вызов с готовыми аргументами, без ``plan`` и LLM — для команды ``inverum rate``."""
        return self.call({"date": on.isoformat(), "currency": code, "amount": str(amount) if amount else None})

    @traced
    def _table(self, on: date) -> _Table | ExternalResult:
        if on in self._cache:
            return self._cache[on]
        try:
            response = self._http.get(self.base_url, params={"date_req": f"{on:%d/%m/%Y}"})
        except httpx.TimeoutException:
            return ExternalResult("timeout", detail="ЦБ не ответил вовремя")
        except httpx.TransportError as e:
            return ExternalResult("unavailable", detail=f"нет соединения с ЦБ: {type(e).__name__}")
        if response.status_code >= 500:
            return ExternalResult("unavailable", detail=f"ЦБ: HTTP {response.status_code}")
        if response.status_code >= 400:
            return ExternalResult("error", detail=f"ЦБ: HTTP {response.status_code}")
        try:
            table = parse_table(response.content)
        except (ET.ParseError, ValueError, KeyError) as e:
            log.warning("cbr_bad_response", reason=f"{type(e).__name__}: {e}")
            return ExternalResult("error", detail="неожиданный ответ ЦБ")
        if on < self.today():
            self._cache[on] = table
        return table

    def _chunk(self, on: date, set_on: date, code: str, title: str, rate: Decimal, amount: Decimal | None) -> Chunk:
        when = f"на {on:%d.%m.%Y}" if set_on == on else f"на {on:%d.%m.%Y} (установлен на {set_on:%d.%m.%Y})"
        lines = [f"Официальный курс ЦБ РФ {when}: 1 {code} ({title}) = {money(rate, 4)} руб."]
        value = money(rate, 4)
        if amount is not None:
            rub = (amount * rate).quantize(KOPECK, rounding=ROUND_HALF_UP)
            value = money(rub, 2)
            lines.append(f"Пересчёт: {money(amount)} {code} × {money(rate, 4)} = {value} руб.")
        text = "\n".join(lines)
        url = f"{self.base_url}?date_req={on:%d/%m/%Y}"
        meta = {"source_path": url, "doc_title": TITLE, "citation": f"{TITLE} {when}", "value": value}
        return Chunk(chunk_id=f"cbr:{on.isoformat()}:{code}", doc_id="cbr", seq=0, text=text, context="",
                     content_hash=sha1_text(text), origin="external", meta=meta)  # fmt: skip


@traced
def parse_table(content: bytes) -> _Table:
    root = ET.fromstring(content)  # кодировку (windows-1251) берёт из XML-заголовка
    set_on = datetime.strptime(root.attrib["Date"], "%d.%m.%Y").date()
    rates: dict[str, tuple[Decimal, str]] = {}
    for v in root.iter("Valute"):
        code = v.findtext("CharCode") or ""
        unit = v.findtext("VunitRate")
        if unit:
            rate = Decimal(unit.replace(",", "."))
        else:  # старые ответы без VunitRate: курс за номинал
            rate = Decimal((v.findtext("Value") or "").replace(",", ".")) / Decimal(v.findtext("Nominal") or "1")
        rates[code] = (rate, v.findtext("Name") or code)
    if not rates:
        raise ValueError("в ответе нет курсов")
    return _Table(set_on, rates)


def money(value: Decimal, places: int | None = None) -> str:
    """Русская запись: пробел между тысячами, запятая. Без ``places`` — дробная часть, только если она есть."""
    if places is None:
        places = 0 if value == value.to_integral_value() else 2
    text = f"{value:,.{places}f}"
    return text.replace(",", " ").replace(".", ",")


def langchain_route(tool: CbrRateTool) -> Route:
    """Курс ЦБ для модели: аргументы — дословные цитаты; ``ground`` проверяет их и получает значения кодом."""
    spec, today = tool.extractor.spec, tool.extractor.today

    def to_plan(args: Mapping[str, Any], question: str, sources: Sequence[str]) -> ToolPlan:
        return tool.plan_found(ground(spec, args, [question, *sources], today()))

    properties = {f.name: {"type": "string", "description": f"{f.hint}; дословная цитата из текста"}
                  for f in spec.fields}  # fmt: skip
    required = [f.name for f in spec.fields if f.required]
    return Route(spec.name, function_schema(spec.name, spec.description, properties, required), to_plan)
