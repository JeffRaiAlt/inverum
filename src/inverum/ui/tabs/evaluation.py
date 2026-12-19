"""Оценка: прогон вопросов eval.questions, сравнение BM25 (baseline) с итоговым решением, ссылка на отчёт."""

from __future__ import annotations

import time
from typing import Any

import gradio as gr

from inverum.client import ApiClient, ApiError

METRICS = ["hit_rate@5", "recall@5", "hit@1", "mrr@10"]


def describe(r: dict[str, Any], base_url: str) -> str:
    lines = [f"**Эксперимент** `{r['exp_id']}` · [открыть отчёт]({base_url}{r['report_url']})", ""]
    if r["retrieval"]:
        lines += ["| поиск | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
        for name, row in r["retrieval"].items():
            label = f"{name} (baseline)" if name == "bm25" else name
            lines.append(f"| {label} | " + " | ".join(f"{row.get(m, 0):.3f}" for m in METRICS) + " |")
    answers = r.get("answers")
    if answers:
        agree = answers.get("status_agreement")
        agreement = f", совпадение статуса с эталоном {agree:.2f}" if agree is not None else ""
        lines += [
            "",
            f"**Ответы:** {answers['statuses']}{agreement}  ",
            f"задержка p50 {answers['latency_ms_p50']} мс, максимум {answers['latency_ms_max']} мс",
        ]
    elif r.get("answers_skipped"):
        lines += ["", f"Ответы не оценивались: {r['answers_skipped']}"]
    return "\n".join(lines)


POLL_S = 1.0  # как часто спрашивать сервис о ходе оценки


def build(client: ApiClient, shared: Any) -> None:
    gr.Markdown("Вопросы — из настройки `eval.questions`. Оценка идёт на текущем индексе и текущих настройках.")
    # этапы по порядку выполнения; info — что этап проверяет и сколько примерно длится
    with gr.Row():
        self_check = gr.Checkbox(
            label="1. Самопроверка индекса", value=True,
            info="Текст случайных фрагментов (eval.self_check_sample) подаётся запросом во все поиски: "
                 "на первом месте должен быть сам фрагмент. Ниже 0,95 — индекс собран с ошибкой. Без LLM, 2–3 минуты.",
        )  # fmt: skip
        retrieval = gr.Checkbox(
            label="2. Поиск по вопросам", value=True,
            info="Каждый вопрос с эталоном ищется BM25, dense, гибридом и reranker-ом: нашёлся ли нужный "
                 "документ, место в нём (пункт, раздел) и фрагмент с цитатой. Без LLM, около минуты.",
        )  # fmt: skip
        answers = gr.Checkbox(
            label="3. Ответы LLM", value=True,
            info="Каждый вопрос проходит весь путь, как в чате: статус против эталона, ссылки, инструменты, "
                 "время ответа. Дольше всего: около 4 минут на 51 вопрос.",
        )  # fmt: skip
    with gr.Row():
        label = gr.Textbox(label="Метка эксперимента", placeholder="необязательно")
        run = gr.Button("Запустить оценку", variant="primary")
    result = gr.Markdown(min_height=90)  # здесь же полоса хода: в пустом блоке нулевой высоты её не видно

    def evaluate(
        with_self_check: bool, with_retrieval: bool, with_answers: bool, name: str,
        progress: gr.Progress = gr.Progress(),
    ) -> str:  # fmt: skip
        """Запуск в фоне на сервисе и опрос его хода. Если оценка уже идёт (вторая вкладка, обновили страницу),
        показывается её ход, новая не запускается."""
        if not (with_self_check or with_retrieval or with_answers):
            return "Выберите хотя бы один этап оценки."
        note = ""
        try:
            client.start_eval(with_answers, name.strip() or None, with_self_check, with_retrieval)
        except ApiError as e:
            if e.status != 409:
                return f"Ошибка: {e}"
            note = "_Оценка уже шла — показан её итог._\n\n"
        try:
            while (job := client.eval_status())["state"] == "running":
                total = job["total"]
                progress((job["done"], total) if total else 0, desc=job["stage"], unit="шагов")
                time.sleep(POLL_S)
        except ApiError as e:
            return f"Ошибка: {e}"
        if job["state"] == "error":
            return f"Оценка завершилась ошибкой: {job['error']}"
        return note + describe(job["result"], client.base_url)

    busy = gr.update(interactive=False, value="Оценка идёт…")
    idle = gr.update(interactive=True, value="Запустить оценку")
    run.click(lambda: busy, outputs=run, queue=False).then(
        evaluate, [self_check, retrieval, answers, label], result
    ).then(lambda: idle, outputs=run)
