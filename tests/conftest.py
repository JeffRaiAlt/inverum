"""Общие фикстуры: документы генерируются в тестах, бинарных файлов в репозитории нет."""

from __future__ import annotations

from pathlib import Path

import docx
import pymupdf
import pytest

from inverum.core.config import AppConfig

REGULATION = [
    ("title", "Регламент настройки шлюза"),
    ("h1", "1. Общие положения"),
    ("p", "Настоящий регламент определяет порядок настройки защищённого шлюза обмена данными."),
    ("h1", "2. Параметры подключения"),
    ("h2", "2.1. Таймауты"),
    ("p", "Таймаут соединения составляет 30 секунд. Таймаут чтения ответа составляет 120 секунд."),
    ("bullet", "повторить попытку не более трёх раз;"),
    ("bullet", "записать ошибку в журнал событий."),
    ("h2", "2.2. Сертификаты"),
    ("p", "Сертификат шлюза действует 365 дней и перевыпускается за 14 дней до окончания срока."),
    ("table", [["Параметр", "Значение"], ["Порт", "8443"], ["Протокол", "TLS 1.3"]]),
    ("h1", "3. Ответственность"),
    ("p", "Ответственным за настройку шлюза назначается администратор информационной безопасности."),
]

HOLIDAYS = [
    ("title", "Положение об отпусках"),
    ("h1", "1. Ежегодный отпуск"),
    ("p", "Продолжительность ежегодного оплачиваемого отпуска составляет 28 календарных дней."),
    ("h1", "2. Порядок оформления"),
    ("p", "Заявление на отпуск подаётся руководителю не позднее чем за две недели до его начала."),
]


def make_docx(path: Path, spec: list[tuple[str, object]]) -> Path:
    d = docx.Document()
    for kind, value in spec:
        if kind == "title":
            d.core_properties.title = str(value)
        elif kind in ("h1", "h2"):
            d.add_heading(str(value), level=int(kind[1]))
        elif kind == "p":
            d.add_paragraph(str(value))
        elif kind == "bullet":
            d.add_paragraph(str(value), style="List Bullet")
        elif kind == "table":
            rows = value  # type: ignore[assignment]
            table = d.add_table(rows=len(rows), cols=len(rows[0]))
            for r, row in enumerate(rows):
                for c, text in enumerate(row):
                    table.cell(r, c).text = text
    path.parent.mkdir(parents=True, exist_ok=True)
    d.save(str(path))
    return path


def make_pdf(path: Path, spec: list[tuple[str, object]]) -> Path:
    """PDF с текстовым слоем и закладками: каждый заголовок 1-го уровня — с новой страницы."""
    pdf = pymupdf.open()
    toc: list[list[object]] = []
    page = None
    html: list[str] = []

    def flush() -> None:
        if page is not None and html:
            page.insert_htmlbox(pymupdf.Rect(50, 50, 545, 790), "".join(html))

    title = None
    for kind, value in spec:
        if kind == "title":
            title = str(value)
            continue
        if kind == "h1" or page is None:
            flush()
            html = []
            page = pdf.new_page()
        if kind in ("h1", "h2"):
            toc.append([int(kind[1]), str(value), pdf.page_count])
            html.append(f"<h{kind[1]}>{value}</h{kind[1]}>")
        elif kind in ("p", "bullet"):
            html.append(f"<p>{value}</p>")
        elif kind == "table":
            html.extend(f"<p>{' — '.join(row)}</p>" for row in value)  # type: ignore[union-attr]
    flush()
    pdf.set_toc(toc)
    if title:
        pdf.set_metadata({"title": title})
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.save(str(path))
    pdf.close()
    return path


def make_blank_pdf(path: Path) -> Path:
    pdf = pymupdf.open()
    pdf.new_page()
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.save(str(path))
    pdf.close()
    return path


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    make_docx(raw / "Регламент шлюза.docx", REGULATION)
    make_docx(raw / "Кадры" / "Положение об отпусках.docx", HOLIDAYS)
    make_pdf(raw / "Регламент шлюза (копия).pdf", REGULATION)
    make_blank_pdf(raw / "скан.pdf")
    (raw / "~$временный.docx").write_bytes(b"lock")
    return raw


def make_config(tmp_path: Path, raw: Path, **sections: dict) -> AppConfig:
    data: dict = {
        "run_name": "test",
        "paths": {"var": str(tmp_path / "var"), "models": str(tmp_path / "models")},
        "source": {"root": str(raw)},
        "embedding": {"type": "hash"},
        "chunking": {"max_tokens": 120, "min_tokens": 10},
        "answer": {"prompt": str(Path(__file__).parents[1] / "prompts" / "answer" / "v1")},
        "logging": {"console": False},
        "rerank": {"enabled": False},  # настоящая модель в тестах не грузится; reranker проверяется подделкой
    }
    for name, values in sections.items():
        data.setdefault(name, {}).update(values)
    return AppConfig.model_validate(data)
