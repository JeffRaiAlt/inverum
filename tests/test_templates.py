from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from inverum.core.templates import Templates, md_cell, num, toml_str


def test_filters() -> None:
    assert num(None) == "—" and num(0.12345) == "0.123" and num(7) == "7"
    assert md_cell("Приказ | 12\nот 01.02") == "Приказ \\| 12 от 01.02"  # таблица Markdown не ломается
    value = 'Папка\\"Регламент" ёлка\n'
    assert tomllib.loads(f"x = {toml_str(value)}")["x"] == value


def test_html_escaped_other_formats_not(tmp_path: Path) -> None:
    (tmp_path / "page.html.j2").write_text("<p>{{ text }}</p>", encoding="utf-8")
    (tmp_path / "note.md.j2").write_text("{{ text }}", encoding="utf-8")
    templates = Templates(tmp_path)
    assert templates.render("page.html.j2", text="<b>&") == "<p>&lt;b&gt;&amp;</p>"
    assert templates.render("note.md.j2", text="<b>&") == "<b>&"


def test_missing_variable_and_folder_fail(tmp_path: Path) -> None:
    (tmp_path / "t.md.j2").write_text("{{ absent }}", encoding="utf-8")
    with pytest.raises(Exception, match="absent"):
        Templates(tmp_path).render("t.md.j2")
    with pytest.raises(FileNotFoundError):
        Templates(tmp_path / "нет")


@pytest.mark.parametrize("name", ["triage/summary.md.j2", "triage/group.md.j2", "triage/decisions.toml.j2",
                                  "eval/experiment.html.j2"])  # fmt: skip
def test_project_templates_exist(name: str) -> None:
    assert (Path("templates") / name).is_file()
