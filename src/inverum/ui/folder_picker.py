"""Выбор папки документов на машине сервиса: путь, переход по подпапкам и дискам, сколько в папке документов.

Папки перечисляет сервис (``GET /admin/folders``), а не браузер: интерфейс и сервис могут работать на разных
машинах, а индексируется папка там, где сервис. Используется на вкладках «Индекс» и «Отбор».
"""

from __future__ import annotations

from typing import Any

import gradio as gr

from inverum.client import ApiClient, ApiError

UP = "↑ на уровень выше"


def choices(view: dict[str, Any]) -> list[tuple[str, str]]:
    """Куда можно перейти: выше, подпапки, диски. Значение — полный путь."""
    sep = "\\" if "\\" in view["path"] else "/"
    base = view["path"].rstrip("\\/")
    out = [(UP, view["parent"])] if view["parent"] else []
    out += [(f"📁 {name}", f"{base}{sep}{name}") for name in view["folders"]]
    return out + [(f"💽 {root}", root) for root in view["roots"] if root.rstrip("\\/") != base]


def describe(view: dict[str, Any]) -> str:
    n = view["documents"]
    if not view["complete"]:
        return f"Файлов для разбора (`source.include`): **не меньше {n}** — папка большая, просмотрена не целиком"
    return f"Файлов для разбора (`source.include`, с подпапками): **{n}** · подпапок: {len(view['folders'])}"


def picker(client: ApiClient, shared: Any, label: str = "Папка с документами") -> gr.Textbox:
    """Поле пути и список переходов; возвращает поле пути — его значение и есть выбранная папка.
    При открытии страницы — текущая папка документов сервиса."""
    with gr.Group():
        with gr.Row():
            path = gr.Textbox(label=label, scale=3, info="путь на машине сервиса; Enter — перейти")
            # allow_custom_value: список переходов меняется после каждого выбора, а Gradio сверяет значение
            # со списком, который уже успел смениться, — и выдаёт «not in the list of choices»
            go = gr.Dropdown(label="Перейти", choices=[], value=None, scale=2, interactive=True,
                             allow_custom_value=True)  # fmt: skip
        info = gr.Markdown(padding=True)

    def show(target: str | None) -> tuple[Any, Any, str]:
        try:
            view = client.folders((target or "").strip() or None)
        except ApiError as e:
            return gr.update(), gr.update(), f"Ошибка: {e}"
        return view["path"], gr.update(choices=choices(view), value=None), describe(view)

    path.submit(show, path, [path, go, info])
    go.input(show, go, [path, go, info])  # input — только выбор пользователя, не сброс value=None из show
    shared.components.setdefault("on_load", []).append((lambda: show(None), [path, go, info]))
    return path
