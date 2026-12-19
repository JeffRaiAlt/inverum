"""Индекс: какие документы проиндексированы, переиндексация папки."""

from __future__ import annotations

from typing import Any

import gradio as gr

from inverum.client import ApiClient, ApiError
from inverum.ui import folder_picker


def describe(info: dict[str, Any]) -> str:
    if not info.get("index_ready"):
        return f"Индекс не построен. Папка по умолчанию: `{info.get('data_dir')}`"
    head = (f"**Папка:** `{info['data_dir']}`  \n**Документов:** {info['documents']} · **фрагментов:** "
            f"{info['chunks']} · **build:** `{info['build_id']}`")  # fmt: skip
    return head + (f"\n\n```\n{info['summary']}\n```" if info.get("summary") else "")


def build(client: ApiClient, shared: Any) -> None:
    status = gr.Markdown()
    data_dir = folder_picker.picker(client, shared)
    run = gr.Button("Индексировать", variant="primary")
    result = gr.Markdown()

    def current() -> str:
        try:
            return describe(client.index_info())
        except ApiError as e:
            return f"Ошибка: {e}"

    def reindex(folder: str) -> tuple[str, str]:
        try:
            r = client.index(folder.strip() or None)
        except ApiError as e:
            return current(), f"Ошибка: {e}"
        cached = " (готовый индекс: документы и настройки не менялись)" if r.get("cached") else ""
        warnings = "".join(f"\n- {w}" for w in r.get("warnings", []))
        return current(), f"Готово за {r['elapsed_sec']} с{cached}.{warnings}"

    # кнопка заблокирована, пока идёт индексация: повторное нажатие не запускает вторую сборку
    busy = gr.update(interactive=False, value="Индексация идёт…")
    idle = gr.update(interactive=True, value="Индексировать")
    run.click(lambda: busy, outputs=run, queue=False).then(reindex, data_dir, [status, result]).then(
        lambda: idle, outputs=run
    )
    shared.components.setdefault("on_load", []).append((current, status))
