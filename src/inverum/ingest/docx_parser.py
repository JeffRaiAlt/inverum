"""Парсер DOCX: python-docx для стилей и метаданных + прямой обход XML в порядке документа.

MVP (mvp.md §3.2): заголовки по стилям и ``outlineLvl``, абзацы, списки (уровень, маркированный
или нумерованный, без вычисления номеров), таблицы, метаданные ``core.xml``.
Автонумерация, сноски, колонтитулы, text box, режим правок — И3.
"""

from __future__ import annotations

import re
from typing import Any, Iterator

import docx
from docx.document import Document as DocxDocument
from lxml import etree

from inverum.core.hashing import make_doc_id
from inverum.core.interfaces import RawSource
from inverum.core.models import Block, BlockType, Document
from inverum.core.observability import get_logger, traced

log = get_logger(__name__)

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_W = f"{{{W}}}"

_HEADING_STYLE_RE = re.compile(r"^(heading|заголовок)\s*(\d)$", re.IGNORECASE)
_TITLE_STYLES = {"title", "название", "заголовок"}


def _q(tag: str) -> str:
    return f"{_W}{tag}"


def _attr(el: etree._Element | None, name: str) -> str | None:
    return None if el is None else el.get(_q(name))


def _run_text(p: etree._Element) -> str:
    """Текст абзаца: w:t, табуляции и переносы; содержимое mc:Fallback пропускается (иначе дубль)."""
    parts: list[str] = []
    for el in p.iter(_q("t"), _q("tab"), _q("br"), _q("cr"), _q("noBreakHyphen")):
        if any(a.tag == f"{{{MC}}}Fallback" for a in el.iterancestors()):
            continue
        tag = etree.QName(el).localname
        if tag == "t":
            parts.append(el.text or "")
        elif tag == "tab":
            parts.append("\t")
        elif tag == "noBreakHyphen":
            parts.append("-")
        else:
            parts.append("\n")
    return "".join(parts)


class _Styles:
    """Свойства стилей с учётом наследования (basedOn): outlineLvl, numPr, имя."""

    def __init__(self, document: DocxDocument) -> None:
        self._by_id: dict[str, etree._Element] = {}
        styles_el = document.styles.element
        for st in styles_el.findall(_q("style")):
            sid = _attr(st, "styleId")
            if sid:
                self._by_id[sid] = st

    def _chain(self, style_id: str | None) -> Iterator[etree._Element]:
        seen: set[str] = set()
        while style_id and style_id not in seen and style_id in self._by_id:
            seen.add(style_id)
            st = self._by_id[style_id]
            yield st
            style_id = _attr(st.find(_q("basedOn")), "val")

    def name(self, style_id: str | None) -> str:
        st = self._by_id.get(style_id or "")
        return (_attr(st.find(_q("name")), "val") or "") if st is not None else ""

    def find_ppr(self, style_id: str | None, tag: str) -> etree._Element | None:
        for st in self._chain(style_id):
            el = st.find(f"{_q('pPr')}/{_q(tag)}")
            if el is not None:
                return el
        return None


class _Numbering:
    """Только тип списка (маркированный / нумерованный) по numId и уровню; номера — И3."""

    def __init__(self, document: DocxDocument) -> None:
        self._fmt: dict[tuple[str, int], str] = {}
        try:
            root = document.part.numbering_part.element
        except (KeyError, NotImplementedError, AttributeError):
            return
        abstract: dict[str, dict[int, str]] = {}
        for an in root.findall(_q("abstractNum")):
            levels = {}
            for lvl in an.findall(_q("lvl")):
                levels[int(_attr(lvl, "ilvl") or 0)] = _attr(lvl.find(_q("numFmt")), "val") or "bullet"
            abstract[_attr(an, "abstractNumId") or ""] = levels
        for num in root.findall(_q("num")):
            levels = abstract.get(_attr(num.find(_q("abstractNumId")), "val") or "", {})
            for ilvl, fmt in levels.items():
                self._fmt[(_attr(num, "numId") or "", ilvl)] = fmt

    def ordered(self, num_id: str, ilvl: int) -> bool:
        return self._fmt.get((num_id, ilvl), "bullet") not in ("bullet", "none")


class DocxParser:
    name = "docx-python-docx@0.1"

    @traced
    def parse(self, source: RawSource) -> Document:
        document = docx.Document(str(source.path))
        styles = _Styles(document)
        numbering = _Numbering(document)
        doc_id = make_doc_id(source.rel_path, source.sha256)

        blocks: list[Block] = []
        stack: list[tuple[int, str]] = []  # (уровень, заголовок)
        title_from_style: str | None = None
        counts: dict[str, int] = {}

        def add(btype: BlockType, text: str, **attrs: Any) -> None:
            blocks.append(
                Block(
                    block_id=f"{doc_id}:b{len(blocks):05d}",
                    type=btype,
                    text=text,
                    section_path=[t for _, t in stack],
                    attrs=attrs,
                )
            )
            counts[btype.value] = counts.get(btype.value, 0) + 1

        def handle_paragraph(p: etree._Element) -> None:
            nonlocal title_from_style
            text = _run_text(p)
            if not text.strip():
                return
            ppr = p.find(_q("pPr"))
            style_id = _attr(ppr.find(_q("pStyle")) if ppr is not None else None, "val")
            style_name = styles.name(style_id)

            level = self._heading_level(ppr, style_id, style_name, styles)
            if level == 0:  # стиль Title — название документа, а не раздел
                title_from_style = title_from_style or text.strip()
                return
            if level is not None:
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, " ".join(text.split())))
                add(BlockType.HEADING, text, level=level, style=style_name)
                return

            num_pr = ppr.find(_q("numPr")) if ppr is not None else None
            if num_pr is None:
                num_pr = styles.find_ppr(style_id, "numPr")
            if num_pr is not None:
                num_id = _attr(num_pr.find(_q("numId")), "val") or ""
                if num_id != "0":  # numId=0 — нумерация явно снята
                    ilvl = int(_attr(num_pr.find(_q("ilvl")), "val") or 0)
                    add(BlockType.LIST_ITEM, text, level=ilvl, ordered=numbering.ordered(num_id, ilvl))
                    return
            add(BlockType.PARAGRAPH, text, style=style_name)

        def handle_table(tbl: etree._Element) -> None:
            rows: list[list[str]] = []
            for tr in tbl.findall(_q("tr")):
                cells = []
                for tc in tr.findall(_q("tc")):
                    paras = [_run_text(p) for p in tc.iter(_q("p"))]
                    cells.append(" ".join(t for t in paras if t.strip()))
                if any(c.strip() for c in cells):
                    rows.append(cells)
            if rows:
                add(BlockType.TABLE, "\n".join(" | ".join(r) for r in rows), rows=rows)

        def walk(container: etree._Element) -> None:
            for child in container:
                tag = etree.QName(child).localname
                if tag == "p":
                    handle_paragraph(child)
                elif tag == "tbl":
                    handle_table(child)
                elif tag == "sdt":  # элемент управления содержимым: обходим его содержимое
                    content = child.find(_q("sdtContent"))
                    if content is not None:
                        walk(content)

        walk(document.element.body)

        props = document.core_properties
        first_heading = next((b.text for b in blocks if b.type == BlockType.HEADING), None)
        title = (props.title or "").strip() or title_from_style or first_heading or source.path.stem
        meta = {
            "parser": self.name,
            "format": "docx",
            "author": props.author or None,
            "created": props.created.isoformat() if props.created else None,
            "modified": props.modified.isoformat() if props.modified else None,
            "block_counts": counts,
        }
        log.info("parse_done", doc_id=doc_id, blocks=len(blocks), headings=counts.get("heading", 0))
        return Document(
            doc_id=doc_id, source_path=source.rel_path, sha256=source.sha256, title=title, blocks=blocks, meta=meta
        )

    @staticmethod
    def _heading_level(
        ppr: etree._Element | None, style_id: str | None, style_name: str, styles: _Styles
    ) -> int | None:
        """Уровень заголовка (1..9), 0 для стиля Title, None — не заголовок."""
        if style_name.strip().lower() in _TITLE_STYLES:
            return 0
        m = _HEADING_STYLE_RE.match(style_name.strip())
        if m:
            return int(m.group(2))
        outline = ppr.find(_q("outlineLvl")) if ppr is not None else None
        if outline is None:
            outline = styles.find_ppr(style_id, "outlineLvl")
        val = _attr(outline, "val")
        if val is not None and val.isdigit() and int(val) < 9:  # 9 — «основной текст»
            return int(val) + 1
        return None
