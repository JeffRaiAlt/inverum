"""Стратегия ``structural`` (stage1 §6.2, mvp.md §3.3).

1. Смена раздела — граница чанка. Заголовки в текст не входят: они в ``section_path`` и контексте.
2. Блоки раздела упаковываются жадно, пока ``tokens(embed_text) <= max_tokens``.
3. Блок больше лимита режется по своим границам: абзац — по предложениям (razdel) с перекрытием,
   таблица — по строкам (``row_records`` делает каждую строку самодостаточной), код — по строкам,
   в крайнем случае — по словам.
4. Хвост короче ``min_tokens`` приклеивается к предыдущему чанку того же раздела, если влезает.
5. Цитата: документ, раздел, пункты и страницы — «Положение об оплате труда, 7. ПОРЯДОК РАСЧЕТА…, п. 7.3–7.4,
   с. 12». Пункты — номера в начале строк фрагмента (``core.numbering``), плюс пункт, который начался
   в предыдущем фрагменте и продолжается в этом.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

from razdel import sentenize

from inverum.chunking.serializer import serialize_block, table_rows_as_records
from inverum.core.hashing import sha1_text
from inverum.core.interfaces import TokenCounter
from inverum.core.models import Block, BlockType, Chunk, Document
from inverum.core.numbering import LEADER_RE, items_label, number_key, numbered_item
from inverum.core.observability import get_logger, traced

log = get_logger(__name__)


@dataclass(frozen=True)
class _Unit:
    text: str
    block_id: str
    page: int | None
    btype: BlockType


class _ItemTracker:
    """Какие пункты стоят во фрагментах раздела. Пункт, начатый в одном фрагменте, продолжается в следующем.

    Перечень внутри пункта пунктами не считается: «1)» не засчитывается никогда, а одиночный номер «1.» —
    если он не дальше текущего пункта верхнего уровня (внутри 7.3 «1.» и «2.» — перечень). Многоуровневый
    номер (5.1) засчитывается всегда: он надёжнее, а случайная строка «7.» из скана не должна его скрывать.
    С новым разделом счёт начинается заново."""

    def __init__(self) -> None:
        self._path: list[str] | None = None
        self._current: str | None = None

    def numbers(self, path: list[str], text: str) -> list[str]:
        if path != self._path:
            self._path, self._current = path, None
        lines = [line for line in text.split("\n") if line.strip() and not LEADER_RE.search(line)]  # без оглавления
        found: list[str] = []
        if self._current and (not lines or numbered_item(lines[0]) is None):
            found.append(self._current)  # фрагмент начинается с продолжения пункта
        for line in lines:
            n = numbered_item(line)
            if n and ("." in n or self._current is None or number_key(n)[0] > number_key(self._current)[0]):
                found.append(n)
                self._current = n
        return found


def format_pages(pages: list[int]) -> str:
    if not pages:
        return ""
    return f"с. {pages[0]}" if pages[0] == pages[-1] else f"с. {pages[0]}–{pages[-1]}"


class StructuralChunker:
    name = "structural"

    def __init__(
        self,
        counter: TokenCounter,
        max_tokens: int = 320,
        min_tokens: int = 40,
        overlap_sentences: int = 1,
        context_template: str = "Документ: {doc_title}. Раздел: {section_path}",
        embed_template: str = "{context}\n{text}",
    ) -> None:
        if min_tokens >= max_tokens:
            raise ValueError("min_tokens должен быть меньше max_tokens")
        self.counter = counter
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.overlap = overlap_sentences
        self.context_template = context_template
        self.embed_template = embed_template

    # ---------- публичное ----------

    @traced
    def chunk(self, doc: Document) -> list[Chunk]:
        drafts: list[tuple[list[str], str, list[_Unit]]] = []
        content = [b for b in doc.blocks if b.type != BlockType.HEADING]
        for path_key, group in groupby(content, key=lambda b: tuple(b.section_path)):
            path = list(path_key)
            context = self._context(doc, path)
            budget = self.max_tokens - self.counter.count(self.embed_template.format(context=context, text=""))
            units = [u for block in group for u in self._units(block, budget, doc.source_path)]
            for packed in self._merge_tail(self._pack(units, budget), budget):
                drafts.append((path, context, packed))
        return self._to_chunks(doc, drafts)

    # ---------- разбиение ----------

    def _context(self, doc: Document, path: list[str]) -> str:
        """Подпись фрагмента по ``context_template``. Заголовки, равные названию документа, в путь раздела
        не входят: название уже стоит в ``{doc_title}``, повтор только съедает бюджет токенов. Таких заголовков
        бывает и два подряд: в приложениях «Приложение 1» стоит и названием, и заголовком внутри."""
        title = doc.title or doc.source_path
        sections = [p for p in path if p != title]
        context = self.context_template.format(doc_title=title, section_path=" › ".join(sections) or "—")
        if self.counter.count(context) > self.max_tokens // 2:  # глубокий путь не должен съесть бюджет
            context = self.context_template.format(doc_title=title, section_path=sections[-1] if sections else "—")
        return context

    def _fits(self, text: str, budget: int) -> bool:
        return self.counter.count(text) <= budget

    def _units(self, block: Block, budget: int, source: str) -> list[_Unit]:
        text = serialize_block(block)

        def unit(t: str) -> _Unit:
            return _Unit(t, block.block_id, block.page, block.type)

        if self._fits(text, budget):
            return [unit(text)]
        if block.type == BlockType.TABLE and block.attrs.get("rows"):
            pieces = table_rows_as_records(block.attrs["rows"])
        elif block.type == BlockType.CODE:
            pieces = text.split("\n")
        else:
            pieces = self._split_sentences(text, budget)
        out: list[_Unit] = []
        for piece in pieces:
            if self._fits(piece, budget):
                out.append(unit(piece))
                continue
            parts = self._split_words(piece, budget)
            # только в журнал сборки: текст не теряется, в сводку разбора не выносится
            log.debug("chunk_word_split", path=source, pieces=len(parts))
            out.extend(unit(p) for p in parts)
        return out

    def _split_sentences(self, text: str, budget: int) -> list[str]:
        sentences = [s.text for s in sentenize(text)]
        pieces: list[str] = []
        current: list[str] = []
        for sent in sentences:
            candidate = " ".join([*current, sent])
            if current and not self._fits(candidate, budget):
                pieces.append(" ".join(current))
                tail = current[-self.overlap :] if self.overlap else []
                current = [*tail, sent] if self._fits(" ".join([*tail, sent]), budget) else [sent]
            else:
                current.append(sent)
        if current:
            pieces.append(" ".join(current))
        return pieces

    def _split_words(self, text: str, budget: int) -> list[str]:
        words = text.split(" ")
        pieces: list[str] = []
        current: list[str] = []
        for word in words:
            if current and not self._fits(" ".join([*current, word]), budget):
                pieces.append(" ".join(current))
                current = []
            current.append(word)
        if current:
            pieces.append(" ".join(current))
        return pieces

    def _pack(self, units: list[_Unit], budget: int) -> list[list[_Unit]]:
        packs: list[list[_Unit]] = []
        current: list[_Unit] = []
        for u in units:
            if current and not self._fits(self._join(current + [u]), budget):
                packs.append(current)
                current = []
            current.append(u)
        if current:
            packs.append(current)
        return packs

    def _merge_tail(self, packs: list[list[_Unit]], budget: int) -> list[list[_Unit]]:
        if len(packs) >= 2 and self.counter.count(self._join(packs[-1])) < self.min_tokens:
            merged = packs[-2] + packs[-1]
            if self._fits(self._join(merged), budget):
                return packs[:-2] + [merged]
        return packs

    @staticmethod
    def _join(units: list[_Unit]) -> str:
        return "\n".join(u.text for u in units)

    # ---------- сборка чанков ----------

    def _to_chunks(self, doc: Document, drafts: list[tuple[list[str], str, list[_Unit]]]) -> list[Chunk]:
        ids = [f"{doc.doc_id}:c{i:04d}" for i in range(len(drafts))]
        chunks = []
        items = _ItemTracker()
        for i, (path, context, units) in enumerate(drafts):
            text = self._join(units)
            pages = sorted({u.page for u in units if u.page is not None})
            block_ids = list(dict.fromkeys(u.block_id for u in units))
            types = list(dict.fromkeys(u.btype.value for u in units))
            title = doc.title or doc.source_path
            section = path[-1] if path and path[-1] != title else ""  # раздел, а не название документа
            label = items_label(items.numbers(path, text))
            citation = ", ".join(p for p in (title, section, label, format_pages(pages)) if p)
            embed_tokens = self.counter.count(self.embed_template.format(context=context, text=text))
            chunks.append(
                Chunk(
                    chunk_id=ids[i],
                    doc_id=doc.doc_id,
                    seq=i,
                    text=text,
                    context=context,
                    section_path=path,
                    pages=pages,
                    block_ids=block_ids,
                    content_hash=sha1_text(text),
                    meta={
                        "source_path": doc.source_path,
                        "doc_title": doc.title,
                        "citation": citation,
                        "content_types": types,
                        "tokens": {"text": self.counter.count(text), "embed": embed_tokens},
                        "prev_id": ids[i - 1] if i > 0 else None,
                        "next_id": ids[i + 1] if i + 1 < len(ids) else None,
                    },
                )
            )
        return chunks
