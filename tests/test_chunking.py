from __future__ import annotations

import pytest

from inverum.chunking.serializer import table_rows_as_records
from inverum.chunking.structural import StructuralChunker, _ItemTracker
from inverum.core.models import Block, BlockType, Document
from inverum.core.numbering import items_label
from inverum.core.text import RegexTokenCounter

COUNTER = RegexTokenCounter()


def doc_with(blocks: list[tuple[BlockType, str, list[str]]], **attrs: dict) -> Document:
    return Document(
        doc_id="doc",
        source_path="doc.docx",
        sha256="0",
        title="Тестовый документ",
        blocks=[
            Block(block_id=f"doc:b{i:05d}", type=t, text=text, section_path=path, attrs=attrs.get(str(i), {}))
            for i, (t, text, path) in enumerate(blocks)
        ],
    )


def chunker(max_tokens: int = 60, min_tokens: int = 5, overlap: int = 1) -> StructuralChunker:
    return StructuralChunker(COUNTER, max_tokens=max_tokens, min_tokens=min_tokens, overlap_sentences=overlap)


def test_section_boundary_and_headings_out_of_text() -> None:
    doc = doc_with(
        [
            (BlockType.HEADING, "1. Раз", ["1. Раз"]),
            (BlockType.PARAGRAPH, "Первый раздел содержит важный текст.", ["1. Раз"]),
            (BlockType.HEADING, "2. Два", ["2. Два"]),
            (BlockType.PARAGRAPH, "Второй раздел содержит другой текст.", ["2. Два"]),
        ]
    )
    chunks = chunker().chunk(doc)
    assert [c.section_path for c in chunks] == [["1. Раз"], ["2. Два"]]
    assert all("Раз" not in c.text.split(".")[0] for c in chunks[1:])
    assert chunks[0].context == "Документ: Тестовый документ. Раздел: 1. Раз"
    assert chunks[0].meta["next_id"] == chunks[1].chunk_id and chunks[1].meta["prev_id"] == chunks[0].chunk_id


def test_context_does_not_repeat_document_title() -> None:
    """Корневой заголовок, равный названию документа, в подпись раздела не попадает: название уже стоит в начале."""
    root = ["Тестовый документ"]
    doc = doc_with(
        [
            (BlockType.PARAGRAPH, "Вводный текст под заголовком документа.", root),
            (BlockType.PARAGRAPH, "Текст седьмого раздела.", [*root, "7. ПОРЯДОК"]),
            (BlockType.PARAGRAPH, "Заголовок повторён внутри документа.", [*root, *root]),
        ]
    )
    assert [c.context for c in chunker().chunk(doc)] == [
        "Документ: Тестовый документ. Раздел: —",
        "Документ: Тестовый документ. Раздел: 7. ПОРЯДОК",
        "Документ: Тестовый документ. Раздел: —",
    ]


def test_token_limit_and_sentence_overlap() -> None:
    sentences = [f"Предложение номер {i} описывает отдельный факт системы." for i in range(12)]
    doc = doc_with([(BlockType.PARAGRAPH, " ".join(sentences), ["1"])])
    chunks = chunker(max_tokens=40).chunk(doc)
    assert len(chunks) > 2
    assert all(c.meta["tokens"]["embed"] <= 40 for c in chunks)
    assert all(c.text.strip() for c in chunks)
    # перекрытие в одно предложение: последнее предложение чанка повторяется в начале следующего
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.text.startswith(a.text.split(". ")[-1].rstrip("."))
    # порядок сохранён: первое вхождение каждого предложения идёт по возрастанию
    joined = " ".join(c.text for c in chunks)
    positions = [joined.index(f"номер {i} ") for i in range(12)]
    assert positions == sorted(positions)


def test_small_blocks_are_packed_together() -> None:
    doc = doc_with([(BlockType.LIST_ITEM, f"пункт {i}", ["1"]) for i in range(5)])
    chunks = chunker().chunk(doc)
    assert len(chunks) == 1
    assert chunks[0].text.splitlines() == [f"- пункт {i}" for i in range(5)]
    assert chunks[0].block_ids == [f"doc:b{i:05d}" for i in range(5)]


def test_table_rows_are_self_contained() -> None:
    assert table_rows_as_records([["Параметр", "Значение"], ["Порт", "8443"]]) == ["Параметр: Порт; Значение: 8443"]
    rows = [["Параметр", "Значение"]] + [[f"параметр {i}", f"значение {i}"] for i in range(30)]
    doc = doc_with([(BlockType.TABLE, "", ["1"])], **{"0": {"rows": rows}})
    chunks = chunker(max_tokens=50).chunk(doc)
    assert len(chunks) > 1
    assert all(line.startswith("Параметр: ") for c in chunks for line in c.text.splitlines())


@pytest.mark.parametrize(
    ("numbers", "label"),
    [
        (["7.3", "7.3.1", "7.4", "7.5"], "п. 7.3–7.5"),  # подпункт названного не пишется, соседние — диапазоном
        (["5.2", "5.4"], "п. 5.2, 5.4"),
        (["4.17", "5"], "п. 4.17, 5"),
        (["1", "3", "5", "7", "9"], "п. 1–9"),  # больше трёх групп — первый и последний
        ([], ""),
    ],
)
def test_items_label(numbers: list[str], label: str) -> None:
    assert items_label(numbers) == label


def test_item_tracker_continues_item_and_skips_lists() -> None:
    items = _ItemTracker()
    path = ["Док", "7. ПОРЯДОК"]
    assert items.numbers(path, "7.3. Зарплата выплачивается.\n1) аванс;\n1. перечень внутри пункта") == ["7.3"]
    assert items.numbers(path, "Продолжение пункта.\n7.4. Следующий.") == ["7.3", "7.4"]  # начало — пункт 7.3
    assert items.numbers(path, "7.\n7.5. Пункт после мусорной строки скана") == ["7.5"]  # «7.» не дальше 7.4
    assert items.numbers(["Док", "8. ИНОЕ"], "Текст без пунктов.") == []  # новый раздел — счёт заново
    assert items.numbers(["Док", "9. СКАН"], "30 битизры — не пункт\n5 лет — тоже") == []
