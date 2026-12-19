"""Парсер PDF на PyMuPDF: только текстовый слой (mvp.md §3.2).

Текст берётся по блокам ``get_text("dict")`` с номером страницы и bbox. Заголовки — только из
закладок (``get_toc``): если закладок нет, документ — один раздел. Docling, OCR, таблицы — И3.
"""

from __future__ import annotations

import pymupdf

from inverum.core.errors import NoTextLayer
from inverum.core.hashing import make_doc_id
from inverum.core.interfaces import RawSource
from inverum.core.models import Block, BlockType, Document
from inverum.core.observability import get_logger, traced

log = get_logger(__name__)


def _norm(s: str) -> str:
    return " ".join(s.lower().replace("ё", "е").split())


class PdfParser:
    name = "pdf-pymupdf@0.1"

    def __init__(self, min_chars_per_page: int = 20) -> None:
        self.min_chars_per_page = min_chars_per_page

    @traced
    def parse(self, source: RawSource) -> Document:
        doc_id = make_doc_id(source.rel_path, source.sha256)
        with pymupdf.open(source.path) as pdf:
            pages = [self._page_blocks(page) for page in pdf]
            toc = pdf.get_toc(simple=True)  # [[уровень, заголовок, страница], …]
            meta_pdf = pdf.metadata or {}
            n_pages = pdf.page_count

        chars = sum(len(text) for page in pages for text, _ in page)
        if chars < self.min_chars_per_page * max(n_pages, 1):
            raise NoTextLayer(f"{source.rel_path}: {chars} символов на {n_pages} стр.")

        # закладки по страницам: заголовок помечается на первом совпавшем блоке своей страницы
        toc_by_page: dict[int, list[tuple[int, str]]] = {}
        for level, title, page_no in toc:
            if title.strip() and page_no >= 1:
                toc_by_page.setdefault(page_no, []).append((level, title.strip()))

        blocks: list[Block] = []
        stack: list[tuple[int, str]] = []

        def add(btype: BlockType, text: str, page: int, bbox: tuple[float, ...] | None, **attrs: object) -> None:
            blocks.append(
                Block(
                    block_id=f"{doc_id}:b{len(blocks):05d}",
                    type=btype,
                    text=text,
                    section_path=[t for _, t in stack],
                    page=page,
                    bbox=bbox,
                    attrs=dict(attrs),
                )
            )

        def open_section(level: int, title: str) -> None:
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))

        for page_no, page_blocks in enumerate(pages, start=1):
            pending = list(toc_by_page.get(page_no, []))
            for text, bbox in page_blocks:
                if pending and _norm(text).startswith(_norm(pending[0][1])):
                    level, title = pending.pop(0)
                    open_section(level, title)
                    add(BlockType.HEADING, text, page_no, bbox, level=level, source="toc")
                    continue
                add(BlockType.PARAGRAPH, text, page_no, bbox)
            for level, title in pending:  # закладка без совпавшего блока: раздел открывается всё равно
                open_section(level, title)

        meta = {
            "parser": self.name,
            "format": "pdf",
            "pages": n_pages,
            "author": meta_pdf.get("author") or None,
            "created": meta_pdf.get("creationDate") or None,
            "toc_entries": len(toc),
            "text_layer": "native",
        }
        title = (meta_pdf.get("title") or "").strip() or (toc[0][1].strip() if toc else None) or source.path.stem
        log.info("parse_done", doc_id=doc_id, blocks=len(blocks), pages=n_pages, toc=len(toc))
        return Document(
            doc_id=doc_id, source_path=source.rel_path, sha256=source.sha256, title=title, blocks=blocks, meta=meta
        )

    @staticmethod
    def _page_blocks(page: pymupdf.Page) -> list[tuple[str, tuple[float, ...]]]:
        out = []
        for b in page.get_text("dict", sort=True)["blocks"]:
            if b.get("type") != 0:  # 1 — изображение
                continue
            lines = ["".join(span["text"] for span in line["spans"]) for line in b["lines"]]
            text = "\n".join(line for line in lines if line.strip())
            if text.strip():
                out.append((text, tuple(round(x, 1) for x in b["bbox"])))
        return out
