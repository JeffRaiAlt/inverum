"""Настройки: форма строится из схемы конфига (GET /admin/config). Новое поле конфига появляется здесь само."""

from __future__ import annotations

import json
from typing import Any

import gradio as gr

from inverum.client import ApiClient, ApiError

GROUPS = {"runtime": "Применяются сразу", "build": "Применяются после переиндексации", "eval": "Оценка"}


def component(field: dict[str, Any]) -> gr.components.Component:
    label, info = field["key"], field["description"] or None
    kind = field["type"]
    if kind == "bool":
        return gr.Checkbox(label=label, info=info)
    if kind == "choice":
        return gr.Dropdown(choices=field["choices"], label=label, info=info)
    if kind in ("int", "float"):
        return gr.Number(label=label, info=info, precision=0 if kind == "int" else None)
    return gr.Textbox(label=label, info=info + " (JSON)" if kind == "json" and info else info, lines=1)


def to_ui(field: dict[str, Any]) -> Any:
    value = field["value"]
    if field["type"] == "json":
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None and field["type"] == "str" else value


def from_ui(field: dict[str, Any], value: Any) -> Any:
    if field["type"] == "json":
        return json.loads(value) if str(value).strip() else None
    if field["type"] == "str" and value == "":
        return None if field["value"] is None else ""
    if field["type"] == "int" and value is not None:
        return int(value)
    return value


def changed(fields: list[dict[str, Any]], values: list[Any]) -> dict[str, Any]:
    """Только изменённые поля: неизменённые не попадают в список ``--set``."""
    out = {}
    for field, value in zip(fields, values, strict=True):
        new = from_ui(field, value)
        if new != field["value"]:
            out[field["key"]] = new
    return out


def describe(view: dict[str, Any]) -> str:
    lines = []
    if view.get("reindex_needed"):
        lines.append("**Изменены настройки сборки: они применятся после переиндексации на вкладке «Индекс».**")
    if view.get("changes"):
        lines.append("Изменения действуют до перезапуска сервиса. Чтобы сохранить, перенесите в конфиг или запуск:")
        lines.append("```\n" + "\n".join(view["changes"]) + "\n```")
    else:
        lines.append("Настройки как при запуске сервиса.")
    return "\n\n".join(lines)


def describe_llm_check(r: dict[str, Any]) -> str:
    """Итог проверки LLM: модель ответила (за сколько и что) или почему нет."""
    where = f"`{r['model']}` @ `{r['base_url']}`"
    if r["ok"] and r["reply"].strip():
        return f"**LLM отвечает:** {where} · {r['ms']} мс · ответ: «{r['reply'].strip()}»"
    if r["ok"]:  # связь есть, но текста нет: обычно модель потратила все токены на рассуждение
        return (f"**LLM отвечает, но текст пустой:** {where} · {r['ms']} мс · finish_reason = "
                f"`{r.get('finish_reason')}`  \n*Что проверить:* модель рассуждает вместо ответа — "
                "llm.reasoning_effort (часть API его не знает) или выбрать модель без рассуждения")  # fmt: skip
    return f"**LLM не отвечает:** {where}  \n**Причина:** {r['reason']}  \n*Что проверить:* {r['hint']}"


def build(client: ApiClient, shared: Any) -> None:
    fields: list[dict[str, Any]] = shared.config_fields
    summary = gr.Markdown()
    with gr.Row():
        apply = gr.Button("Применить", variant="primary")
        reset = gr.Button("Вернуть как при запуске")
    inputs: list[gr.components.Component] = []
    for group, title in GROUPS.items():
        sections = dict.fromkeys(f["key"].split(".")[0] for f in fields if f["group"] == group)
        if not sections:
            continue
        gr.Markdown(f"### {title}")
        for section in sections:
            with gr.Accordion(f"[{section}]", open=False):
                if section == "llm":
                    _build_llm_check(client)
                for field in (f for f in fields if f["key"].split(".")[0] == section):
                    inputs.append(component(field))

    def show(view: dict[str, Any]) -> list[Any]:
        values = {f["key"]: f for f in view["fields"]}
        fields[:] = [values.get(f["key"], f) for f in fields]
        return [describe(view), *(to_ui(f) for f in fields)]

    def load() -> list[Any]:
        try:
            return show(client.config())
        except ApiError as e:
            return [f"Ошибка: {e}", *(gr.skip() for _ in fields)]

    def save(*values: Any) -> list[Any]:
        try:
            return show(client.configure(changed(fields, list(values))))
        except (ApiError, ValueError) as e:
            return [f"**Не применено:** {e}", *(gr.skip() for _ in fields)]

    def restore() -> list[Any]:
        try:
            return show(client.reset_config())
        except ApiError as e:
            return [f"Ошибка: {e}", *(gr.skip() for _ in fields)]

    apply.click(save, inputs, [summary, *inputs])
    reset.click(restore, None, [summary, *inputs])
    shared.components.setdefault("on_load", []).append((load, [summary, *inputs]))


def _build_llm_check(client: ApiClient) -> None:
    gr.Markdown("Если вы изменили настройки, перед проверкой нажмите «Применить».")
    with gr.Row():
        check = gr.Button("Проверить подключение к LLM")
    checked = gr.Markdown()

    def check_llm() -> str:
        try:
            return describe_llm_check(client.check_llm())
        except ApiError as e:
            return f"Ошибка: {e}"

    # кнопка заблокирована, пока идёт запрос: модель может отвечать десятки секунд, если ещё загружается
    busy = gr.update(interactive=False, value="Проверка идёт…")
    idle = gr.update(interactive=True, value="Проверить подключение к LLM")
    check.click(lambda: busy, outputs=check, queue=False).then(check_llm, None, checked).then(
        lambda: idle, outputs=check
    )
