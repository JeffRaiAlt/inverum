"""Сборка интерфейса из вкладок и подключение к FastAPI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gradio as gr
from fastapi.responses import FileResponse

from inverum import SLOGAN
from inverum.client import ApiClient
from inverum.ui import tabs


@dataclass
class Shared:
    """Что вкладки передают друг другу: например, trace_id последнего ответа для вкладки «Трейс»."""

    config_fields: list[dict[str, Any]]
    components: dict[str, Any] = field(default_factory=dict)


# Оформление — стандартная тема Gradio: оттенок задаёт цвет основных кнопок, флажков, ползунков и полосы хода.
# Другой цвет — другой оттенок из gr.themes.colors (blue, cyan, indigo, teal …), другая тема — gr.themes.Soft() и т. п.
THEME = gr.themes.Default(primary_hue="sky", secondary_hue="sky").set(
    button_secondary_background_fill="*primary_100",  # второстепенные кнопки — светло-голубые, а не серые
    button_secondary_background_fill_hover="*primary_200",
    button_secondary_text_color="*primary_800",
)

Tab = tuple[str, Callable[[ApiClient, Shared], None]]
TABS: list[Tab] = [
    ("Чат", tabs.chat.build),
    ("Индекс", tabs.index.build),
    ("Отбор", tabs.triage.build),
    ("Настройки", tabs.settings.build),
    ("Оценка", tabs.evaluation.build),
    ("Трейс", tabs.trace.build),
]


def build_ui(client: ApiClient, config_fields: list[dict[str, Any]] | None = None) -> gr.Blocks:
    """``config_fields`` — поля формы настроек; без них берутся из ``GET /admin/config``."""
    shared = Shared(config_fields if config_fields is not None else client.config()["fields"])
    with gr.Blocks(title="inverum") as blocks:
        gr.HTML(
            '<header style="display:flex;align-items:center;gap:1rem;flex-wrap:wrap">'
            '<img src="/inverum.png" alt="inverum" width="195" height="65" style="border-radius:6px">'
            f'<strong style="font-size:1.15rem">{SLOGAN}</strong></header>'
        )
        for title, build in TABS:
            with gr.Tab(title):
                build(client, shared)
        for fn, outputs in shared.components.get("on_load", []):  # данные — при открытии страницы, а не при сборке
            blocks.load(fn, outputs=outputs)
    return blocks


def mount(app: Any, api_url: str, config_fields: list[dict[str, Any]]) -> None:
    @app.get("/inverum.png", include_in_schema=False)
    def logo() -> FileResponse:
        return FileResponse(Path(__file__).with_name("inverum.png"), media_type="image/png")

    gr.mount_gradio_app(app, build_ui(ApiClient(api_url), config_fields), path="/ui", footer_links=[], theme=THEME)
