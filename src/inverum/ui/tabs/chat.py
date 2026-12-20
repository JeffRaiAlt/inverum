"""Чат: вопрос -> ответ с источниками, найденные фрагменты и какие внешние инструменты вызывались.

Внешние инструменты не включаются в чате: вопрос всегда уходит с ``mode = local_plus_external``, а что вызывать,
решает сервис по ``external.tools``. Пустой список — наружу не уходит ничего."""

from __future__ import annotations

import json
from typing import Any

import gradio as gr

from inverum.client import ApiClient, ApiError

STATUS = {"answered": "ответ", "insufficient_evidence": "недостаточно данных", "error": "ошибка"}
TOOL_STATUS = {"ok": "ответил", "disabled": "не вызывался", "unavailable": "недоступен",
               "timeout": "не ответил вовремя", "error": "ошибка"}  # fmt: skip


def format_answer(data: dict[str, Any]) -> str:
    lines = [data.get("answer") or "—"]
    if data.get("sources"):
        # номер — тот же [n], что в тексте ответа: место фрагмента в выдаче, а не порядковый номер в списке
        lines.append("\n**Источники (номер — место в выдаче search):**")
        for s in data["sources"]:
            title = s.get("citation") or s["doc_id"]
            link = f"[{title}]({s['url']})" if s.get("url") else title
            lines.append(f"- [{s['n']}] {link} — «{_short(s.get('excerpt', ''))}»")
    lines += format_tools(data.get("external_source", {}))
    lines += format_llm_error((data.get("detail") or {}).get("llm_error"))
    status = f"Статус: {STATUS.get(data.get('status'), data.get('status'))}"
    if (data.get("detail") or {}).get("cached"):  # тот же вопрос уже задавали: ответ из кэша, без поиска и LLM
        status += " · из кэша"
    return "\n".join([*lines, "", f"*{status}*"])


def format_llm_error(error: dict[str, Any] | None) -> list[str]:
    """Почему LLM не ответила: причина от провайдера и что проверить. Сбоя не было — пусто."""
    if not error:
        return []
    return [f"\n**Причина:** {error['reason']}", f"*Что проверить:* {error['hint']}"]


def format_tools(ext: dict[str, Any]) -> list[str]:
    """Какие внешние инструменты вызывались, что ушло наружу и дошло ли до ответа. Нет инструментов — пусто."""
    tools = ext.get("tools", [])
    if not tools:  # инструменты не настроены или до них не дошло (нет индекса)
        return [f"\n*Внешние инструменты: {ext['detail']}*"] if ext.get("detail") else []
    lines = ["\n**Внешние инструменты:**"]
    for t in tools:
        if t.get("used"):
            state = "использован в ответе"
        elif t.get("status") == "ok":
            state = "ответил, в ответ не вошёл"
        else:
            state = TOOL_STATUS.get(t.get("status"), t.get("status"))
        sent = f" · отправлено: `{json.dumps(t['args'], ensure_ascii=False)}`" if t.get("args") else ""
        detail = f" ({t['detail']})" if t.get("detail") else ""
        lines.append(f"- {t.get('name')} — {state}{detail}{sent}")
    return lines


def retrieved_rows(data: dict[str, Any]) -> list[list[Any]]:
    return [[r["rank"], r["doc_id"], r["source_type"], r["score"], _short(r["excerpt"], 300)]
            for r in data.get("retrieved", [])]  # fmt: skip


def _short(text: str, limit: int = 220) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def build(client: ApiClient, shared: Any) -> None:
    chatbot = gr.Chatbot(label="Диалог", height=480)
    with gr.Row():
        question = gr.Textbox(placeholder="Вопрос по документам", show_label=False, scale=6, autofocus=True)
        send = gr.Button("Спросить", variant="primary", scale=1)
    with gr.Row():
        top_k = gr.Slider(1, 20, value=5, step=1, label="Сколько фрагментов искать (top_k)")
        clear = gr.Button("Очистить", scale=0)
    trace_id = gr.Textbox(label="trace_id ответа — подробности на вкладке «Трейс»", interactive=False)
    with gr.Accordion("Найденные фрагменты", open=False):
        found = gr.Dataframe(headers=["#", "документ", "тип", "оценка", "фрагмент"], wrap=True, interactive=False)
    shared.components["last_trace_id"] = trace_id

    def respond(text: str, history: list[dict[str, Any]], k: int) -> tuple[Any, ...]:
        if not text.strip():
            return history, "", gr.skip(), gr.skip()
        try:
            data = client.ask(text, external=True, top_k=int(k))  # инструменты — по external.tools сервиса
            reply, rows, tid = format_answer(data), retrieved_rows(data), data.get("trace_id", "")
        except ApiError as e:
            reply, rows, tid = f"Ошибка: {e}", [], ""
        history = [*history, {"role": "user", "content": text}, {"role": "assistant", "content": reply}]
        return history, "", rows, tid

    for event in (send.click, question.submit):
        event(respond, [question, chatbot, top_k], [chatbot, question, found, trace_id])
    clear.click(lambda: ([], [], ""), outputs=[chatbot, found, trace_id])
