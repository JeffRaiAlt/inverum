"""Шаблоны Jinja2: промпты (``prompts/``) и отчёты (``templates/``). Одно окружение и одни фильтры для всех.

Код готовит данные, шаблон их только оформляет: вычислений и выбора данных в шаблонах нет.
HTML-шаблоны (``*.html.j2``) экранируются автоматически, остальные — нет.

Фильтры:
- ``num`` — число для таблицы: дробное с 3 знаками, ``None`` -> «—»;
- ``md_cell`` — значение для ячейки таблицы Markdown: «|» экранируется, переносы строк -> пробел;
- ``toml_str`` — строка TOML в кавычках с экранированием;
- ``one_line`` — переносы строк -> пробел (например, для комментария TOML).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jinja2


def num(value: Any) -> str:
    if value is None:
        return "—"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def one_line(value: Any) -> str:
    return " ".join(str(value).split())


def md_cell(value: Any) -> str:
    return one_line(value).replace("|", "\\|")


def toml_str(value: Any) -> str:
    return json.dumps(str(value), ensure_ascii=False)  # строка JSON — допустимая базовая строка TOML


class Templates:
    """Каталог шаблонов. ``trim_blocks=False`` — для промптов: пробелы в них берутся как написаны в файле."""

    def __init__(self, directory: Path, *, trim_blocks: bool = True) -> None:
        if not directory.is_dir():
            raise FileNotFoundError(f"каталог шаблонов не найден: {directory}")
        self.directory = directory
        self.env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(str(directory), encoding="utf-8"),
            undefined=jinja2.StrictUndefined,
            autoescape=jinja2.select_autoescape(["html", "html.j2"], default_for_string=False, default=False),
            trim_blocks=trim_blocks,
            lstrip_blocks=trim_blocks,
            keep_trailing_newline=True,
        )
        self.env.filters.update(num=num, md_cell=md_cell, toml_str=toml_str, one_line=one_line)

    def render(self, name: str, **context: Any) -> str:
        return self.env.get_template(name).render(**context)
