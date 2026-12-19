"""Нормализатор ``detect_sections``: заголовки разделов по тексту (stage1 §5.6, ``normalize.detect_sections``).

Если документ собран из текста PDF или скана, разметки заголовков в нём нет: каждая строка — обычный абзац.
``SectionDetector`` находит заголовки разделов по самим строкам и проставляет ``section_path``, после чего
чанкер и цитаты работают с ними как с настоящими. Документ со своей разметкой (больше одного заголовка)
возвращается без изменений.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from inverum.core.models import Block, BlockType, Document
from inverum.core.numbering import APPENDIX_RE, LEADER_RE, is_caps, letters, numbered_title
from inverum.core.observability import traced

_KEYWORD_RE = re.compile(r"^(?:раздел|глава)\s+(\d{1,2}|[ivx]{1,5})(?:[.\s]|$)", re.IGNORECASE)
_APPENDIX_TAIL_RE = re.compile(r"[\s.|]*(?:к\s.{1,60})?")  # после «Приложение № 1» — только «к Политике …»
_PAGE_NUMBER_RE = re.compile(r"\s\d{1,3}$")
_TRAILING_NOISE_RE = re.compile(r"[\s|.,]+$")  # хвост от распознавания скана

MAX_LINES = 3  # длинный заголовок бывает разорван на несколько строк
MAX_TITLE = 160
MIN_SIMILARITY = 0.7  # заголовок в тексте и в оглавлении: допуск на ошибки распознавания


@dataclass(frozen=True)
class Heading:
    title: str
    lines: int  # сколько абзацев занимает
    number: str = ""  # «2.1»; у приложения номера нет


class TableOfContents:
    """Пункты оглавления: строки «1. Название ........ 5», в том числе разорванные на несколько строк."""

    def __init__(self, lines: Sequence[str]) -> None:
        self._titles: dict[str, list[str]] = {}
        for i, line in enumerate(lines):
            if not LEADER_RE.search(line):
                continue
            entry = LEADER_RE.split(line)[0].strip()
            for back in range(1, MAX_LINES + 1):
                numbered = numbered_title(entry)
                if numbered:
                    self._titles.setdefault(numbered[0], []).append(letters(numbered[1]))
                    break
                if i < back or LEADER_RE.search(lines[i - back]):
                    break
                entry = f"{lines[i - back]} {entry}"

    def __contains__(self, number: str) -> bool:
        return number in self._titles

    def similarity(self, number: str, title: str) -> float:
        known = self._titles.get(number, [])
        return max((SequenceMatcher(None, t, letters(title), autojunk=False).ratio() for t in known), default=0.0)


class _Outline:
    """Открытые разделы в текущем месте документа."""

    def __init__(self) -> None:
        self.in_appendix = False  # приложение после разделов: оглавление документа к нему не относится
        self._seen_sections = False
        self._open: list[Heading] = []

    @property
    def path(self) -> list[str]:
        return [h.title for h in self._open]

    @property
    def top_number(self) -> int:
        """Номер открытого раздела верхнего уровня; 0 — ещё ни одного."""
        number = next((h.number for h in self._open if h.number), "0").split(".")[0]
        return int(number) if number.isdigit() else 0

    def enter(self, heading: Heading) -> None:
        if not heading.number:  # приложение закрывает все разделы, своя нумерация в нём начинается заново
            self.in_appendix = self._seen_sections  # «Приложение № 1 к приказу» до разделов — сам документ
            self._open = [heading]
            return
        self._seen_sections = True
        # родитель — только раздел, с номера которого начинается этот: 3.3 не вкладывается во 2
        self._open = [h for h in self._open if not h.number or heading.number.startswith(f"{h.number}.")]
        self._open.append(heading)

    def close_if_passed(self, line: str) -> None:
        """Пункт «4.1 …» внутри раздела 3: заголовок раздела 4 не распознан. Лучше без раздела, чем с чужим."""
        if self.top_number and re.match(rf"^{self.top_number + 1}\.1[.\s]+[А-ЯЁ]", line):
            self._open = [h for h in self._open if not h.number]


class SectionDetector:
    """Шаг цепочки нормализаторов: ``Document -> Document``. Берётся первое сработавшее правило."""

    name = "detect_sections"

    @traced
    def __call__(self, doc: Document) -> Document:
        if sum(b.type == BlockType.HEADING for b in doc.blocks) > 1:
            return doc  # у документа своя разметка
        lines = [" ".join(b.text.split()) if b.type == BlockType.PARAGRAPH else "" for b in doc.blocks]
        toc = TableOfContents(lines)
        outline = _Outline()
        blocks: list[Block] = []
        i = 0
        while i < len(lines):
            block = doc.blocks[i]
            heading = self._detect(lines, i, toc, outline)
            if heading is None:
                outline.close_if_passed(lines[i])
                blocks.append(block.model_copy(update={"section_path": [*block.section_path, *outline.path]}))
                i += 1
                continue
            outline.enter(heading)
            blocks.append(
                block.model_copy(
                    update={
                        "type": BlockType.HEADING,
                        "text": heading.title,
                        "section_path": [*block.section_path, *outline.path],
                        "attrs": {"level": len(block.section_path) + len(outline.path), "detected": True},
                    }
                )
            )
            i += heading.lines
        return doc.model_copy(update={"blocks": blocks})

    def _detect(self, lines: Sequence[str], i: int, toc: TableOfContents, outline: _Outline) -> Heading | None:
        line = lines[i]
        if not line or len(line) > MAX_TITLE or LEADER_RE.search(line):
            return None
        rules: tuple[Callable[..., Heading | None], ...] = (
            self._from_contents,
            self._numbered_caps,
            self._before_first_item,
            self._keyword,
            self._appendix,
        )
        for rule in rules:
            heading = rule(lines, i, toc, outline)
            if heading is not None and not self._inside_contents(lines, i + heading.lines):
                return heading
        return None

    @staticmethod
    def _inside_contents(lines: Sequence[str], after: int) -> bool:
        """Сразу за строкой идёт отточие — это разорванный пункт оглавления, а не заголовок."""
        return after < len(lines) and bool(LEADER_RE.search(lines[after]))

    # ---------- правила ----------

    @staticmethod
    def _from_contents(lines: Sequence[str], i: int, toc: TableOfContents, outline: _Outline) -> Heading | None:
        """Строка (или несколько подряд) совпадает с пунктом оглавления."""
        numbered = numbered_title(lines[i])
        if numbered is None or numbered[0] not in toc or outline.in_appendix:
            return None
        number, first = numbered
        best, best_score, title = None, MIN_SIMILARITY, ""
        for count, part in enumerate([first, *lines[i + 1 : i + MAX_LINES]], start=1):
            if count > 1 and (numbered_title(part) or LEADER_RE.search(part)):
                break
            title = f"{title} {part}".strip()
            score = toc.similarity(number, title)
            if score > best_score:
                best, best_score = Heading(f"{number}. {title}", count, number), score
        return best if best and not _PAGE_NUMBER_RE.search(best.title) else None

    @staticmethod
    def _numbered_caps(lines: Sequence[str], i: int, toc: TableOfContents, outline: _Outline) -> Heading | None:
        """«4. МАТЕРИАЛЬНАЯ ПОМОЩЬ», в том числе с продолжением КАПСОМ на следующих строках."""
        numbered = numbered_title(lines[i])
        if numbered is None or "." in numbered[0] or not is_caps(numbered[1]):
            return None
        number = numbered[0]
        parts = [numbered[1]]
        for line in lines[i + 1 : i + MAX_LINES]:
            if not is_caps(line) or numbered_title(line):
                break
            parts.append(line)
        title = _TRAILING_NOISE_RE.sub("", " ".join(parts))
        if _PAGE_NUMBER_RE.search(title) or LEADER_RE.search(title):  # пункт оглавления с номером страницы
            return None
        return Heading(f"{number}. {title}", len(parts), number)

    @staticmethod
    def _before_first_item(lines: Sequence[str], i: int, toc: TableOfContents, outline: _Outline) -> Heading | None:
        """«3. Название», а следом пункт «3.1». Шаг инструкции отсекают оглавление и порядок номеров."""
        numbered = numbered_title(lines[i])
        if numbered is None or "." in numbered[0] or not numbered[1][0].isupper():
            return None
        number = numbered[0]
        if int(number) != 1 and int(number) <= outline.top_number:
            return None
        parts = [numbered[1]]
        for line in lines[i + 1 : i + 1 + MAX_LINES]:
            if re.match(rf"^\W*{number}\.1[.\s]", line):
                break
            if not line or not line[0].islower():  # продолжение заголовка начинается со строчной
                return None
            parts.append(line)
        else:
            return None
        title = _TRAILING_NOISE_RE.sub("", " ".join(parts))
        if title.endswith((":", ";")) or len(title) > MAX_TITLE or _PAGE_NUMBER_RE.search(title):
            return None
        if number in toc and not outline.in_appendix and toc.similarity(number, title) < MIN_SIMILARITY:
            return None
        return Heading(f"{number}. {title}", len(parts), number)

    @staticmethod
    def _keyword(lines: Sequence[str], i: int, toc: TableOfContents, outline: _Outline) -> Heading | None:
        """«Раздел 2. Обязанности работников …», «Глава IV»."""
        match = _KEYWORD_RE.match(lines[i])
        if match is None or not lines[i][0].isupper() or _PAGE_NUMBER_RE.search(lines[i][match.end() :]):
            return None
        parts = [lines[i]]
        for line in lines[i + 1 : i + MAX_LINES]:
            if not line or not line[0].islower() or LEADER_RE.search(line):
                break
            parts.append(line)
        title = " ".join(parts)
        return Heading(title, len(parts), match[1].upper()) if len(title) <= MAX_TITLE else None

    @staticmethod
    def _appendix(lines: Sequence[str], i: int, toc: TableOfContents, outline: _Outline) -> Heading | None:
        """«Приложение № 1», «Приложение Б», «Приложение № 1 к Политике»."""
        match = APPENDIX_RE.match(lines[i])
        if match is None or not _APPENDIX_TAIL_RE.fullmatch(lines[i][match.end() :]):
            return None  # строка — сам заголовок приложения, а не фраза «Приложение № 1 содержит …»
        return Heading(_TRAILING_NOISE_RE.sub("", lines[i]), 1)
