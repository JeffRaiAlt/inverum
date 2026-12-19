"""Разбор ``evidence_hint`` в стиле Dataset A: «A-HR-006, п. 7.3–7.4», «A-SUP-026 + A-SUP-032».

Грамматика повторяет манеру эксперта этого набора; для другого набора пишется свой разбор (``HintParser``).

1. Части через «+» или «;» — разные документы или примечания. Документ части — тот из ``doc_ids``, чей id
   стоит в ней отдельным словом. Часть без такого id («внешний источник», «курс ЦБ РФ») пропускается.
2. Примечание «(не путать с …)» или «(см. …)» отбрасывается. Места в остальных скобках уточняют предыдущее
   место или дают ему другую нумерацию: «раздел 2 (п. 2.8)», «п. 2 (новая ред. п. 7.1)» — подходит любой.
3. Места части:

   ==================================  ========================================  ======================
   в подсказке                         место                                     сколько мест
   ==================================  ========================================  ======================
   ``п. 7.3–7.4``                      пункты 7.3 и 7.4                          1 (диапазон — одно)
   ``п. 5.2, 5.4–5.5``                 пункт 5.2; пункты 5.4–5.5                 2
   ``шаги 1–2``                        пункты 1 и 2                              1
   ``раздел 2``                        раздел 2                                  1
   ``раздел 1 «Термины»``              раздел «Термины»                          1
   ``разделы «А» и «Б»``               раздел «А»; раздел «Б»                    2
   ``Приложение № 1``                  приложение 1                              1
   ==================================  ========================================  ======================

   Текст, который не разобрался («таблица порядка действий»), возвращается в ``unparsed`` — для отчёта.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from inverum.core.interfaces import Locator, ParsedHint, Place
from inverum.core.numbering import N

_RANGE = rf"{N}(?:\s*[–—-]\s*{N})?"
_NUMBERS = rf"{_RANGE}(?:\s*,\s*{_RANGE})*"
_TITLES = r"«[^»]+»(?:\s*(?:,|и)\s*«[^»]+»)*"
_HINT_RE = re.compile(
    rf"(?P<titled>раздел[а-я]*\s+(?:(?P<tnum>{N})\s*)?(?P<titles>{_TITLES}))"
    rf"|(?P<items>(?:раздел[а-я]*|пп?\.|пункт[а-я]*|шаг[а-я]*)\s*(?P<numbers>{_NUMBERS}))"
    rf"|(?P<appendix>приложени[а-я]*\s*(?:№\s*)?(?P<app>\d{{1,2}}|[А-ЯA-Z])(?![\w.]))",
    re.IGNORECASE,
)
_NOTE_RE = re.compile(r"\((?:не путать|см\.)[^)]*\)", re.IGNORECASE)  # примечание, а не место
_FILLER_RE = re.compile(r"(?:новая\s+)?ред(?:\.|акция)", re.IGNORECASE)  # «новая ред. п. 7.1»
MAX_RANGE = 20  # «п. 1–30» не раскрывается в 30 пунктов: берутся только концы


def _doc_re(doc_id: str) -> re.Pattern[str]:
    """Id отдельным словом: «A-HR-01» не находится внутри «A-HR-010»."""
    return re.compile(rf"(?<![\w-]){re.escape(doc_id)}(?![\w-])")


def _expand(text: str) -> list[str]:
    """«7.3–7.4» -> [7.3, 7.4]; «1–2» -> [1, 2]; номера разной глубины — только концы."""
    ends = [x.strip() for x in re.split(r"[–—-]", text)]
    if len(ends) == 1:
        return ends
    a, b = (e.split(".") for e in ends)
    if len(a) != len(b) or a[:-1] != b[:-1] or not 0 < int(b[-1]) - int(a[-1]) <= MAX_RANGE:
        return ends
    return [".".join([*a[:-1], str(n)]) for n in range(int(a[-1]), int(b[-1]) + 1)]


def _places_of(match: re.Match[str], doc_id: str) -> list[Place]:
    """Места из одного совпадения ``_HINT_RE``."""
    label = " ".join(match[0].split())
    if match["titled"]:
        titles = tuple(Locator("title", t) for t in re.findall(r"«([^»]+)»", match["titles"]))
        if match["tnum"]:  # «раздел 1 «Термины»»: название точнее номера, а «1.» стоит и в любом списке
            return [Place(doc_id, label, titles)]
        return [Place(doc_id, f"раздел «{t.value}»", (t,)) for t in titles]
    if match["items"]:
        word = match["items"][: match.start("numbers") - match.start()].strip()
        kind = "section" if word.lower().startswith("раздел") else "item"
        return [
            Place(doc_id, f"{word} {' '.join(part.split())}", tuple(Locator(kind, n) for n in _expand(part)))
            for part in match["numbers"].split(",")
        ]
    return [Place(doc_id, label, (Locator("appendix", match["app"].upper()),))]


class DatasetAHintParser:
    """``HintParser`` для подсказок Dataset A. Документ без мест («A-SUP-017») мест не даёт."""

    name = "dataset_a"

    def parse(self, hint: str, doc_ids: Sequence[str]) -> ParsedHint:
        places: list[Place] = []
        unparsed: list[str] = []
        for part in re.split(r"[+;]", hint):
            doc_id = next((d for d in doc_ids if _doc_re(d).search(part)), None)
            if doc_id is None:
                continue  # внешний источник, курс ЦБ, примечание
            text = _NOTE_RE.sub(" ", _doc_re(doc_id).sub(" ", part))
            brackets = [(m.start(), m.end()) for m in re.finditer(r"\([^)]*\)", text)]
            for m in _HINT_RE.finditer(text):
                found = _places_of(m, doc_id)
                in_brackets = any(a < m.start() < b for a, b in brackets)
                if in_brackets and places and places[-1].doc_id == doc_id:  # уточнение предыдущего места
                    prev = places[-1]
                    places[-1] = Place(
                        doc_id,
                        prev.label + "".join(f" ({p.label})" for p in found),
                        prev.locators + tuple(loc for p in found for loc in p.locators),
                    )
                else:
                    places += found
            left = _FILLER_RE.sub(" ", _HINT_RE.sub(" ", text))
            left = " ".join(re.sub(r"[(),.:]|\bи\b", " ", left).split())
            if re.search(r"[^\W\d_]{3,}", left):
                unparsed.append(left)
        return ParsedHint(places, unparsed)
