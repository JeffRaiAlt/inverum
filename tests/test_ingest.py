from __future__ import annotations

from pathlib import Path

import pytest
from conftest import HOLIDAYS, REGULATION, make_blank_pdf, make_docx, make_pdf

from inverum.core.errors import NoTextLayer
from inverum.core.interfaces import RawSource
from inverum.core.models import Block, BlockType, Document
from inverum.ingest.connector import FsConnector
from inverum.ingest.detect import detect_format
from inverum.ingest.docx_parser import DocxParser
from inverum.ingest.normalizers import CLEANERS
from inverum.ingest.pdf_parser import PdfParser


def source(path: Path) -> RawSource:
    return next(FsConnector(path.parent, [path.name], []).list_sources())


@pytest.fixture(params=["docx", "pdf"])
def parsed(request: pytest.FixtureRequest, tmp_path: Path) -> Document:
    if request.param == "docx":
        return DocxParser().parse(source(make_docx(tmp_path / "reg.docx", REGULATION)))
    return PdfParser().parse(source(make_pdf(tmp_path / "reg.pdf", REGULATION)))


class TestParserContract:
    """Общие проверки для любого парсера (Liskov: DOCX и PDF взаимозаменяемы)."""

    def test_title_and_ids(self, parsed: Document) -> None:
        assert parsed.title == "Регламент настройки шлюза"
        ids = [b.block_id for b in parsed.blocks]
        assert len(ids) == len(set(ids))
        assert all(i.startswith(parsed.doc_id + ":b") for i in ids)

    def test_sections(self, parsed: Document) -> None:
        para = next(b for b in parsed.blocks if "30 секунд" in b.text)
        assert para.section_path == ["2. Параметры подключения", "2.1. Таймауты"]
        last = next(b for b in parsed.blocks if "администратор" in b.text)
        assert last.section_path == ["3. Ответственность"]

    def test_reading_order(self, parsed: Document) -> None:
        texts = " ".join(b.text for b in parsed.blocks)
        assert texts.index("Общие положения") < texts.index("30 секунд") < texts.index("администратор")


def test_docx_lists_and_tables(tmp_path: Path) -> None:
    doc = DocxParser().parse(source(make_docx(tmp_path / "reg.docx", REGULATION)))
    items = [b for b in doc.blocks if b.type == BlockType.LIST_ITEM]
    assert [b.attrs["ordered"] for b in items] == [False, False]
    table = next(b for b in doc.blocks if b.type == BlockType.TABLE)
    assert table.attrs["rows"] == [["Параметр", "Значение"], ["Порт", "8443"], ["Протокол", "TLS 1.3"]]


def test_pdf_pages(tmp_path: Path) -> None:
    doc = PdfParser().parse(source(make_pdf(tmp_path / "reg.pdf", REGULATION)))
    assert next(b for b in doc.blocks if "администратор" in b.text).page == 3
    assert doc.meta["pages"] == 3


def test_pdf_without_text_layer(tmp_path: Path) -> None:
    with pytest.raises(NoTextLayer):
        PdfParser().parse(source(make_blank_pdf(tmp_path / "scan.pdf")))


def test_detect_by_signature_not_extension(tmp_path: Path) -> None:
    real_docx = make_docx(tmp_path / "x.docx", HOLIDAYS)
    renamed = real_docx.rename(tmp_path / "x.pdf")
    assert detect_format(renamed) == "docx"


def test_connector_filters_and_sorts(dataset: Path) -> None:
    rels = [s.rel_path for s in FsConnector(dataset, ["**/*.docx", "**/*.pdf"], ["**/~$*"]).list_sources()]
    assert rels == sorted(rels)
    assert "~$временный.docx" not in rels
    assert "Кадры/Положение об отпусках.docx" in rels


def test_normalizers() -> None:
    doc = Document(
        doc_id="d",
        source_path="d.docx",
        sha256="0",
        blocks=[
            Block(block_id="d:b0", type=BlockType.PARAGRAPH, text="Пере­нос​  и\nстрока тут "),
            Block(block_id="d:b1", type=BlockType.PARAGRAPH, text=" ​ "),
            Block(block_id="d:b2", type=BlockType.CODE, text="a  =  1\nb = 2"),
        ],
    )
    for cls in CLEANERS:
        doc = cls()(doc)
    assert [b.text for b in doc.blocks] == ["Перенос и строка тут", "a = 1\nb = 2"]
