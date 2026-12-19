"""Поиск места ответа в документе: ``Place`` (из разбора подсказки, ``HintParser``) -> фрагменты документа.

От формата подсказки не зависит: на вход — места с готовыми способами поиска (``Locator``), разбор подсказок
отдельно (``eval/hints``). Правила разметки текста — общие, из ``core.numbering``.

Место ищется по строкам текста фрагментов (``locate``), а не по ``section_path``: метрика не зависит от
распознавания разделов и одинаково считается на любом индексе.

- Пункт N — от строки, которая начинается с номера N («7.3.», «7.3 », «1.Название», «| 5.1.» в таблице,
  «Шаг 1»), до первой строки с номером дальше по порядку и не вложенным в N: 7.3 заканчивается на 7.4 или 8,
  а не на 7.3.1 и не на «1)» внутри пункта.
- Раздел N — так же, но начало — заголовок: «2. ОСНОВНЫЕ ПОЛОЖЕНИЯ» (КАПСОМ), «Раздел 2 …» или строка
  из оглавления. Иначе «раздел 1» совпал бы с каждым нумерованным списком. Заголовка нет — ищется как пункт.
- Раздел «Название» — от строки с этим названием (номер перед ним не мешает: «1.Настройка PhonerLite») до
  строки со следующим названием из оглавления документа; без оглавления — только сама строка.
- Приложение — от строки «Приложение № N» до следующего приложения.

Строки оглавления (с отточием) местом не считаются. Если номер встречается несколько раз (приказ и регламент
нумеруют с 1), подходит любое вхождение: подсказка их не различает.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from inverum.core.interfaces import Locator, Place
from inverum.core.models import Chunk
from inverum.core.numbering import (
    LEADER_RE,
    LEADING_NUMBER_RE,
    NUMBERED_RE,
    appendix_number,
    inside,
    is_caps,
    letters,
    number_key,
)

MIN_TITLE = 6  # короче — не название раздела, а случайное совпадение начала строки


# ---------- поиск места в документе ----------


def _same_title(line: str, title: str) -> bool:
    """Строка — это название: одно начинается с другого, и общая часть не короче половины длинного.
    «Суть метода оценки» подходит к «Суть метода», «Настройка Open VPN» — к «Настройка OpenVPN»."""
    a, b = letters(LEADING_NUMBER_RE.sub("", line)), letters(LEADING_NUMBER_RE.sub("", title))
    if min(len(a), len(b)) < MIN_TITLE:
        return False
    return (a.startswith(b) or b.startswith(a)) and min(len(a), len(b)) / max(len(a), len(b)) >= 0.5


@dataclass(frozen=True)
class _Line:
    chunk_id: str
    text: str
    toc: bool  # строка оглавления


class DocumentLines:
    """Строки фрагментов одного документа по порядку и его оглавление.

    Заголовок раздела в тексте фрагмента не стоит — он в ``section_path``. Поэтому заголовки, которые
    открываются в этом фрагменте, ставятся строками перед его текстом: начало и конец раздела находятся так же,
    как в документе, где заголовки остались обычными строками."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.lines: list[_Line] = []
        opened: list[str] = []
        for c in sorted(chunks, key=lambda c: c.seq):
            same = next((i for i, (a, b) in enumerate(zip(opened, c.section_path)) if a != b), None)
            same = min(len(opened), len(c.section_path)) if same is None else same
            self.lines += [_Line(c.chunk_id, title, False) for title in c.section_path[same:]]
            opened = c.section_path
            self.lines += [
                _Line(c.chunk_id, line.strip(), bool(LEADER_RE.search(line)))
                for line in c.text.split("\n")
                if line.strip()
            ]
        toc = [i for i, line in enumerate(self.lines) if line.toc]
        self.body_start = toc[-1] + 1 if toc else 0  # названия разделов ищутся после оглавления
        self.toc_titles = [LEADER_RE.split(self.lines[i].text)[0].strip() for i in toc]

    def locate(self, place: Place) -> set[str]:
        """Фрагменты, где стоит место: любой из способов, любое вхождение."""
        found: set[str] = set()
        for loc in place.locators:
            for start, end in self._spans(loc):
                found.update(line.chunk_id for line in self.lines[start:end])
        return found

    def _spans(self, loc: Locator) -> list[tuple[int, int]]:
        lines = self.lines
        if loc.kind in ("item", "section"):
            starts = [i for i, line in enumerate(lines) if self._is_item(line, loc.value)]
            if loc.kind == "section":
                starts = [i for i in starts if self._is_heading(lines[i].text, loc.value)] or starts
            return [(i, self._item_end(i, loc.value)) for i in starts]
        if loc.kind == "appendix":
            starts = [i for i, line in enumerate(lines) if not line.toc and appendix_number(line.text) == loc.value]
            return [(i, self._next(i, lambda t: appendix_number(t) not in (None, loc.value))) for i in starts]
        starts = [
            i for i in range(self.body_start, len(lines)) if not lines[i].toc and _same_title(lines[i].text, loc.value)
        ]
        others = [t for t in self.toc_titles if not _same_title(t, loc.value)]
        return [(i, self._title_end(i, others)) for i in starts]

    @staticmethod
    def _is_item(line: _Line, number: str) -> bool:
        match = NUMBERED_RE.match(line.text)
        return not line.toc and match is not None and inside(match["n"], number)

    def _is_heading(self, text: str, number: str) -> bool:
        """Заголовок раздела ``number``, а не пункт списка: «Раздел 2», КАПС или строка оглавления."""
        match = NUMBERED_RE.match(text)
        if match is None or match["n"] != number:
            return False
        return bool(match["word"]) or is_caps(match["rest"]) or any(_same_title(text, t) for t in self.toc_titles)

    def _title_end(self, start: int, others: list[str]) -> int:
        """Конец раздела с названием: следующее название из оглавления; если у названия есть номер
        («1. Термины») — и следующий раздел по номеру. Без того и другого — только строка названия."""
        ends = []
        if others:
            ends.append(self._next(start, lambda t: any(_same_title(t, o) for o in others)))
        match = NUMBERED_RE.match(self.lines[start].text)
        if match:
            ends.append(self._item_end(start, match["n"]))
        return min(ends) if ends else start + 1

    def _item_end(self, start: int, number: str) -> int:
        """Первая строка с номером дальше по порядку и не внутри пункта, или следующее приложение."""

        def ends(text: str) -> bool:
            match = NUMBERED_RE.match(text)
            if match and not inside(match["n"], number) and number_key(match["n"]) > number_key(number):
                return True
            return appendix_number(text) is not None

        return self._next(start, ends)

    def _next(self, start: int, stop: object) -> int:
        for i in range(start + 1, len(self.lines)):
            if not self.lines[i].toc and stop(self.lines[i].text):  # type: ignore[operator]
                return i
        return len(self.lines)
