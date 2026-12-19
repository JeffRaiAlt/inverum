"""Трейс: что нашлось, что ушло в LLM и почему такой статус — по trace_id ответа."""

from __future__ import annotations

from typing import Any

import gradio as gr

from inverum.client import ApiClient, ApiError


def stages(trace: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for s in trace.get("stages", []):
        extra = {k: v for k, v in s.items() if k not in ("stage", "status", "ms")}
        rows.append([s["stage"], s.get("status"), s.get("ms"), ", ".join(f"{k}={v}" for k, v in extra.items())[:400]])
    return rows


def build(client: ApiClient, shared: Any) -> None:
    with gr.Row():
        trace_id = gr.Textbox(label="trace_id", placeholder="из ответа в чате или из /ask", scale=4)
        show = gr.Button("Показать", variant="primary", scale=1)
    table = gr.Dataframe(headers=["стадия", "статус", "мс", "подробности"], wrap=True, interactive=False)
    with gr.Accordion("Трейс целиком (JSON)", open=False):
        raw = gr.JSON()

    def find(tid: str) -> tuple[Any, Any]:
        if not tid.strip():
            return [], None
        try:
            trace = client.trace(tid)
        except ApiError as e:
            gr.Warning(str(e))
            return [], None
        return stages(trace), trace

    show.click(find, trace_id, [table, raw])
    last = shared.components.get("last_trace_id")
    if last is not None:  # новый ответ в чате — его trace_id сразу здесь
        last.change(lambda tid: tid, last, trace_id)
