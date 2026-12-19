"""Отбор: точные копии, мусор и группы похожих версий в папке — без индексации, как ``inverum triage --no-copy``.

Только просмотр итога: решения по группам пока принимаются в ``configs/triage_decisions.toml`` (docs/triage.md).
"""

from __future__ import annotations

import re
from typing import Any

import gradio as gr

from inverum.client import ApiClient, ApiError
from inverum.ui import folder_picker

MAX_GROUPS = 50  # подробно показываются первые группы, как в summary.md; все — в groups.json


def _sim(value: Any) -> str:
    return f"{value:.2f}" if isinstance(value, int | float) else "—"


def format_groups(groups: list[dict[str, Any]], titles: dict[str, str]) -> str:
    """Группы на ручной разбор: файлы с их статусом и попарное сходство имён и содержимого."""
    if not groups:
        return ""
    lines = ["## Группы подробно", ""]
    for g in groups[:MAX_GROUPS]:
        lines += [f"### {g['group']} · правило `{g['rule']}` · файлов: {len(g['members'])}", "",
                  "| Файл | Статус | Размер | Изменён |", "|---|---|---|---|"]  # fmt: skip
        for m in g["members"]:
            status = titles.get(m["status"], m["status"])
            kb = max(1, round(m["size"] / 1024))
            lines.append(f"| {_cell(m['path'])} | {status} | {kb} КБ | {str(m['modified_at'])[:10]} |")
        if g.get("pairs"):
            lines += ["", "| Файл A | Файл B | Сходство имён | Сходство текста |", "|---|---|---|---|"]
            lines += [f"| {_cell(p['a'])} | {_cell(p['b'])} | {_sim(p.get('name_sim'))} | "
                      f"{_sim(p.get('content_sim'))} |" for p in g["pairs"]]  # fmt: skip
        lines.append("")
    if len(groups) > MAX_GROUPS:
        lines.append(f"_Показаны {MAX_GROUPS} групп из {len(groups)}; все — в `groups.json` отчёта._")
    return "\n".join(lines)


def describe(r: dict[str, Any]) -> str:
    """Отчёт отбора: summary.md как есть (заголовки на уровень ниже — вкладка уже под заголовком), затем группы."""
    summary = re.sub(r"(?m)^#", "##", r["summary"])
    head = f"Готово за {r['elapsed_sec']} с · отчёт: `{r['report_dir']}`"
    return "\n\n".join(x for x in (head, summary, format_groups(r["groups"], r["status_titles"])) if x)


def build(client: ApiClient, shared: Any) -> None:
    gr.Markdown(
        "Проверка папки перед индексацией: точные копии, временные файлы и группы похожих версий одного документа. "
        "Ничего не индексируется, папка не меняется. Правила — `triage.rules`, ручные решения — `triage.decisions`."
    )
    data_dir = folder_picker.picker(client, shared)
    run = gr.Button("Проверить папку", variant="primary")
    result = gr.Markdown(min_height=90)  # здесь же индикатор хода: в пустом блоке нулевой высоты его не видно

    def check(folder: str, progress: gr.Progress = gr.Progress()) -> str:
        progress(None, desc="разбор документов и поиск копий…")
        try:
            return describe(client.triage(folder.strip() or None))
        except ApiError as e:
            return f"Ошибка: {e}"

    busy = gr.update(interactive=False, value="Проверка идёт…")
    idle = gr.update(interactive=True, value="Проверить папку")
    run.click(lambda: busy, outputs=run, queue=False).then(check, data_dir, result).then(lambda: idle, outputs=run)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")
