"""Поиск места в строках фрагментов (inverum.eval.places). Места берутся из разбора Dataset A: так короче."""

from __future__ import annotations

from inverum.core.interfaces import Locator, Place
from inverum.core.models import Chunk
from inverum.eval.hints.dataset_a import DatasetAHintParser
from inverum.eval.places import DocumentLines


def chunks(*texts: str, paths: list[list[str]] | None = None) -> list[Chunk]:
    return [
        Chunk(chunk_id=f"c{i}", doc_id="d", seq=i, text=t, context="", content_hash=f"h{i}",
              section_path=(paths or [[]] * len(texts))[i])
        for i, t in enumerate(texts)
    ]  # fmt: skip


def where(doc: list[Chunk], kind: str, value: str) -> list[str]:
    place = DatasetAHintParser().parse(f"D, {kind} {value}", ["D"]).places[0]
    return sorted(DocumentLines(doc).locate(place))


def test_item_ends_at_next_item_not_at_nested_list() -> None:
    doc = chunks(
        "7.2. Предыдущий пункт.",
        "7.3. Пункт.\n1) перечень внутри пункта;\n7.3.1. Подпункт.",
        "Продолжение пункта 7.3.",
        "7.4. Следующий.\n5 лет — не номер пункта.",
        "8. РАЗДЕЛ",
    )
    assert where(doc, "п.", "7.3") == ["c1", "c2"]
    assert where(doc, "п.", "7.3–7.4") == ["c1", "c2", "c3"]


def test_item_in_table_row_and_without_space() -> None:
    doc = chunks("| 5.1. Требования к паролю | да |", "| 5.2. Срок | 90 |", "1.Настройка PhonerLite")
    assert where(doc, "п.", "5.1") == ["c0"]
    assert where(doc, "п.", "1") == ["c2"]


def test_section_number_prefers_heading_over_numbered_list() -> None:
    doc = chunks("1. Утвердить положение.\n2. Назначить ответственного.", "2. ОСНОВНЫЕ ПОЛОЖЕНИЯ\nТекст раздела.",
                 "3. ПОРЯДОК")  # fmt: skip
    assert where(doc, "раздел", "2") == ["c1"]  # «2.» в приказе — пункт, а не раздел
    assert where(doc, "п.", "2") == ["c0", "c1"]  # пункт ищется в любом вхождении


def test_title_runs_to_next_contents_entry() -> None:
    doc = chunks(
        "Оглавление\nСоздание заявки ........ 2\nНастройка OpenVPN ........ 3\nВозможные ошибки ........ 4",
        "Создание заявки\nНапишите письмо.",
        "Подробности заявки.",
        "Настройка OpenVPN\nСкачайте профиль.",
        "Возможные ошибки",
    )
    assert where(doc, "раздел", "«Создание заявки»") == ["c1", "c2"]  # строка оглавления — не место
    assert where(doc, "раздел", "«Настройка OpenVPN»") == ["c3"]


def test_heading_from_section_path_counts_as_line() -> None:
    """Заголовок ушёл из текста в section_path: раздел всё равно находится и заканчивается на следующем."""
    doc = chunks("Текст о терминах.", "Ещё термины.", "Текст положений.",
                 paths=[["Регламент", "1. Термины и определения"], ["Регламент", "1. Термины и определения"],
                        ["Регламент", "2. Общие положения"]])  # fmt: skip
    assert where(doc, "раздел", "1 «Термины и определения»") == ["c0", "c1"]
    assert where(doc, "раздел", "2") == ["c2"]


def test_appendix_runs_to_next_appendix() -> None:
    doc = chunks("Согласно Приложению № 1 к приказу.", "Приложение № 1\nФорма.", "Приложение № 2\nДругое.")
    assert where(doc, "", "Приложение № 1") == ["c1"]  # упоминание внутри фразы — не начало приложения


def test_missing_place_finds_nothing() -> None:
    assert DocumentLines(chunks("1. Один.", "2. Два.")).locate(Place("d", "п. 7", (Locator("item", "7"),))) == set()
