"""Общие правила разметки текста (inverum.core.numbering): одни для разделов, цитат и оценки."""

from __future__ import annotations

import pytest

from inverum.core.numbering import appendix_number, is_caps, numbered_item, numbered_title


@pytest.mark.parametrize(
    ("line", "number"),
    [
        ("7.3. Пункт", "7.3"),
        ("2.1 текст без точки", "2.1"),  # многоуровневому номеру хватает пробела
        ("2.10 текст", "2.10"),
        ("7 Текст с заглавной", "7"),
        ("| 5.1. Ячейка таблицы", "5.1"),
        ("Раздел 2 Общие положения", "2"),
        ("5 лет со дня увольнения", None),  # одиночное число без точки и заглавной — не пункт
        ("16 (шестнадцати) часов", None),  # количество прописью в скобках — не пункт
        ("“ 2.1.6.8. сообщать", "2.1.6.8"),  # кавычка перед номером — след распознавания скана
        ("1) элемент перечня", None),  # перечень внутри пункта — не пункт
    ],
)  # fmt: skip
def test_numbered_item(line: str, number: str | None) -> None:
    assert numbered_item(line) == number


def test_numbered_title() -> None:
    assert numbered_title("3. — Порядок работы") == ("3", "Порядок работы")  # тире — след распознавания
    assert numbered_title("Раздел 2 Общие") is None and numbered_title("1) перечень") is None


@pytest.mark.parametrize(
    ("line", "number"),
    [("Приложение № 1 к Политике", "1"), ("ПРИЛОЖЕНИЕ Б", "Б"), ("приложение 1 к настоящему приказу", None),
     ("Приложения к приказу", None)],
)  # fmt: skip
def test_appendix_number(line: str, number: str | None) -> None:
    assert appendix_number(line) == number


def test_caps_counts_latin_too() -> None:
    assert is_caps("4. МАТЕРИАЛЬНАЯ ПОМОЩЬ") and is_caps("VPN SETUP") and not is_caps("4. Порядок")
