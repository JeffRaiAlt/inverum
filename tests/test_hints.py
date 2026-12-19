"""Разбор evidence_hint в стиле Dataset A (inverum.eval.hints.dataset_a) и подключение своего разбора."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from conftest import make_config

from inverum.core.interfaces import Locator, ParsedHint, Place
from inverum.core.models import Chunk
from inverum.eval.hints.dataset_a import DatasetAHintParser
from inverum.pipeline import contract_eval, factory

PARSER = DatasetAHintParser()


def places(hint: str, *doc_ids: str) -> list[tuple[str, str, list[str]]]:
    return [(p.doc_id, p.label, [loc.value for loc in p.locators]) for p in PARSER.parse(hint, doc_ids).places]


@pytest.mark.parametrize(
    ("hint", "expected"),
    [
        ("A-1, п. 7.3–7.4", [("A-1", "п. 7.3–7.4", ["7.3", "7.4"])]),  # диапазон — одно место
        ("A-1, п. 5.2, 5.4–5.5", [("A-1", "п. 5.2", ["5.2"]), ("A-1", "п. 5.4–5.5", ["5.4", "5.5"])]),
        ("A-1, раздел 2 (п. 2.8)", [("A-1", "раздел 2 (п. 2.8)", ["2", "2.8"])]),  # уточнение в скобках
        ("A-1, раздел 1 «Термины»", [("A-1", "раздел 1 «Термины»", ["Термины"])]),  # название точнее номера
        ("A-1, разделы «А б в г» и «Д е ж з»", [("A-1", "раздел «А б в г»", ["А б в г"]),
                                              ("A-1", "раздел «Д е ж з»", ["Д е ж з"])]),
        ("A-1 п. 6.4 + A-2 Приложение № 1", [("A-1", "п. 6.4", ["6.4"]), ("A-2", "Приложение № 1", ["1"])]),
        ("A-1 шаги 1–2", [("A-1", "шаги 1–2", ["1", "2"])]),
        ("A-1 (не путать с A-3 п. 4)", []),  # примечание — не место
        ("A-1 + внешний источник (Википедия: TCP)", []),  # только документ
        ("A-1 п. 5.10; курс ЦБ РФ на 10.12.2026", [("A-1", "п. 5.10", ["5.10"])]),
        ("A-1, п. 1–30", [("A-1", "п. 1–30", ["1", "30"])]),  # длинный диапазон не раскрывается
    ],
)  # fmt: skip
def test_dataset_a_grammar(hint: str, expected: list[tuple[str, str, list[str]]]) -> None:
    assert places(hint, "A-1", "A-2") == expected


def test_unparsed_rest_is_reported() -> None:
    parsed = PARSER.parse("A-1, таблица порядка действий, п. 1", ["A-1"])
    assert [p.label for p in parsed.places] == ["п. 1"] and parsed.unparsed == ["таблица порядка действий"]
    assert PARSER.parse("A-1 п. 2 (новая ред. п. 7.1)", ["A-1"]).unparsed == []  # «новая ред.» — не остаток


def test_doc_id_is_a_whole_word() -> None:
    """Id ищется отдельным словом: «A-HR-01» не находится внутри «A-HR-010»."""
    assert places("A-HR-010, п. 3", "A-HR-01", "A-HR-010") == [("A-HR-010", "п. 3", ["3"])]


class _Colon:
    """Свой разбор для другого набора: подсказка вида «doc_id:номер пункта»."""

    name = "colon"

    def parse(self, hint: str, doc_ids: Sequence[str]) -> ParsedHint:
        doc_id, _, number = hint.partition(":")
        return ParsedHint([Place(doc_id, f"п. {number}", (Locator("item", number),))] if doc_id in doc_ids else [])


def test_own_parser_plugs_into_evaluation(tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Другой формат подсказок — свой класс в HINT_PARSERS и настройка eval.hint_parser; поиск места общий."""
    monkeypatch.setitem(factory.HINT_PARSERS._items, "colon", lambda cfg: _Colon())
    parser = factory.make_hint_parser(make_config(tmp_path, dataset, eval={"hint_parser": "colon"}))
    chunk = Chunk(chunk_id="d:0", doc_id="d", seq=0, text="1. Один.\n2. Два.", context="", content_hash="h")
    question = contract_eval.Question(id="q", question="?", expected_doc_ids=["d"], evidence_hint="d:2")
    found, problems = contract_eval.resolve_places([question], [chunk], parser)
    assert problems == [] and [sorted(e.chunk_ids) for e in found["q"]] == [["d:0"]]
