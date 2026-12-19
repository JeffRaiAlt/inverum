"""Нормализатор detect_sections: заголовки разделов по тексту (inverum.ingest.sections)."""

from __future__ import annotations

from pathlib import Path

from conftest import make_config

from inverum.core.models import Block, BlockType, Document
from inverum.ingest.sections import SectionDetector
from inverum.pipeline import factory


def detect(*lines: str, headings: int = 1) -> list[tuple[list[str], str]]:
    """Строки документа -> (путь раздела без названия документа, текст) для обычных абзацев."""
    blocks = [Block(block_id=f"h{i}", type=BlockType.HEADING, text="Документ") for i in range(headings)]
    blocks += [Block(block_id=f"b{i}", type=BlockType.PARAGRAPH, text=t) for i, t in enumerate(lines)]
    doc = SectionDetector()(Document(doc_id="d", source_path="d.docx", sha256="0", blocks=blocks))
    return [(b.section_path, b.text) for b in doc.blocks if b.type == BlockType.PARAGRAPH]


def test_contents_give_nested_sections_and_join_broken_title() -> None:
    found = detect(
        "1. Порядок организации доступа к информации .......... 3",
        "1.1. Приём на работу .......... 4",
        "1. Порядок организации",
        "доступа к информации",
        "Общий текст.",
        "1.1. Приём на работу",
        "Текст о приёме.",
    )
    top = "1. Порядок организации доступа к информации"
    assert found[2:] == [([top], "Общий текст."), ([top, "1.1. Приём на работу"], "Текст о приёме.")]


def test_contents_tolerate_recognition_errors() -> None:
    assert detect("2. Термины и опредепения ........ 5", "2. Термины и определения", "Текст.")[-1][0] == [
        "2. Термины и определения"
    ]


def test_caps_keyword_and_first_item_rules() -> None:
    assert detect("4. МАТЕРИАЛЬНАЯ", "ПОМОЩЬ", "Текст.") == [(["4. МАТЕРИАЛЬНАЯ ПОМОЩЬ"], "Текст.")]
    assert detect("Раздел 2. Обязанности", "работников", "2.1. Текст.") == [
        (["Раздел 2. Обязанности работников"], "2.1. Текст.")
    ]
    assert detect("3. Доступ в помещения", "3.1. Текст.") == [(["3. Доступ в помещения"], "3.1. Текст.")]


def test_ordinary_lines_are_not_headings() -> None:
    lines = [
        "5. Нажмите кнопку «Сохранить»",  # шаг инструкции: за ним нет пункта 5.1
        "6. Закройте окно",
        "4. МАТЕРИАЛЬНАЯ ПОМОЩЬ 4",  # оглавление без отточия
        "Раздел 4. Обеспечение функционирования",  # первая строка разорванного пункта оглавления
        "системы управления ........ 7",
        "Приложение к приказу о приёме",
    ]
    assert detect(*lines) == [([], line) for line in lines]


def test_instruction_step_inside_document_with_contents() -> None:
    found = detect(
        "1. Веб-почта ........ 1", "2. Настройка Outlook ........ 2",
        "1. Веб-почта", "2. Введите временный пароль", "2.1 Нажмите «Далее»",
    )  # fmt: skip
    assert "2. Введите временный пароль" in [text for _, text in found]  # остался обычным абзацем


def test_missed_heading_closes_previous_section() -> None:
    """Заголовок раздела 2 не распознан: пункт 2.1 остаётся без раздела, а не с чужим."""
    assert detect("1. ОБЩИЕ ПОЛОЖЕНИЯ", "1.1. Текст.", "2.1. Другой раздел.") == [
        (["1. ОБЩИЕ ПОЛОЖЕНИЯ"], "1.1. Текст."),
        ([], "2.1. Другой раздел."),
    ]


def test_appendix_restarts_numbering() -> None:
    found = detect("3. ОБЩИЕ ПОЛОЖЕНИЯ", "Текст.", "Приложение № 1", "1. Форма заявки", "1.1. Поле.")
    assert found[-1][0] == ["Приложение № 1", "1. Форма заявки"]


def test_document_with_own_headings_is_untouched() -> None:
    assert detect("1. ОБЩИЕ ПОЛОЖЕНИЯ", "Текст.", headings=2) == [([], "1. ОБЩИЕ ПОЛОЖЕНИЯ"), ([], "Текст.")]


def test_last_normalizer_by_default(tmp_path: Path, dataset: Path) -> None:
    """Включён по умолчанию и идёт последним: заголовки ищутся по уже очищенным строкам.
    ``normalize.detect_sections = false`` убирает только его, очистка текста остаётся."""

    def steps(**normalize: bool) -> list[str]:
        return [n.name for n in factory.make_ingestor(make_config(tmp_path, dataset, normalize=normalize)).normalizers]

    assert steps()[-1] == SectionDetector.name
    assert steps(detect_sections=False) == steps()[:-1]
