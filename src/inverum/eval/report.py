"""Результаты оценки — только данные: metrics.json, per_query.jsonl, answers.jsonl.

Представление строится отдельно: краткий итог в консоли (``summary_lines``) и HTML-страница (``html_report``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from inverum.eval.evaluator import EvalResult


def write_results(result: EvalResult, out_dir: Path, header: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps({**header, **result.metrics}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for name, rows in (("per_query.jsonl", result.per_query), ("answers.jsonl", result.answers)):
        if rows:
            with (out_dir / name).open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _fmt(v: Any) -> str:
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def _hit_recall(title: str, section: dict[str, Any]) -> list[str]:
    """Таблица HitRate@5 / Recall@5 по ретриверам и по категориям: одна форма для документов и мест."""
    lines = [title]
    for name, row in section["by_retriever"].items():
        lines.append(f"  {name:<7} " + "  ".join(f"{k}={_fmt(v)}" for k, v in row.items()))
    cats = section.get("by_category") or {}
    if len(cats) > 1:
        lines.append(
            "  hybrid hit_rate@5 / recall@5 по категориям: "
            + ", ".join(
                f"{c}={_fmt(r['hit_rate@5'].get('hybrid'))}/{_fmt(r['recall@5'].get('hybrid'))}"
                for c, r in cats.items()
            )
        )
    return lines


def summary_lines(metrics: dict[str, Any]) -> list[str]:
    """Несколько строк для консоли: главное, без таблиц и списков вопросов."""
    lines = []
    docs = metrics.get("retrieval_docs")
    places = metrics.get("retrieval_places")
    retrieval = metrics.get("retrieval")
    if "no_questions" in metrics:
        lines.append(str(metrics["no_questions"]))
    if docs:
        lines += _hit_recall(f"поиск по doc_id (контракт), вопросов {docs['questions']}:", docs)
    if places:
        title = f"поиск до места (evidence_hint), вопросов {places['questions']}, мест {places['places']}:"
        lines += _hit_recall(title, places)
    if retrieval:
        lines.append(f"поиск до фрагмента (evidence_quote), вопросов {retrieval['questions_resolved']}:")
        for name, row in retrieval["by_retriever"].items():
            lines.append(f"  {name:<7} " + "  ".join(f"{k}={_fmt(v)}" for k, v in row.items()))
    contract = metrics.get("contract_answers")
    if contract and not contract["statuses"]:  # только наши вопросы custom: итогов контракта нет
        by_cat = contract.get("status_agreement_by_category") or {}
        lines.append(
            "ответы: вопросов контракта нет; совпадение статуса "
            + ", ".join(f"{c}={_fmt(v)}" for c, v in by_cat.items())
        )
    elif contract:
        lines.append(
            f"ответы (контракт): {contract['statuses']}, совпадение со статусом "
            f"{_fmt(contract['status_agreement'])}, задержка p50/max {contract['latency_ms_p50']}/"
            f"{contract['latency_ms_max']} мс"
        )
        by_cat = contract.get("status_agreement_by_category") or {}
        if len(by_cat) > 1:
            lines.append(
                "  совпадение статуса по категориям: " + ", ".join(f"{c}={_fmt(v)}" for c, v in by_cat.items())
            )
    problems = metrics.get("questions_problems")
    if problems:
        lines.append(f"проблемы в golden dataset: {len(problems)} (подробно — metrics.json, questions_problems)")
    self_check = metrics.get("chunk_self")
    if self_check:
        hits = ", ".join(f"{n}={_fmt(r['hit@1'])}" for n, r in self_check["by_retriever"].items())
        lines.append(f"chunk_self hit@1: {hits}")
    answers = metrics.get("answers")
    if answers and answers.get("questions"):
        lines.append(
            "ответы: "
            + ", ".join(
                f"{k}={_fmt(answers[k])}"
                for k in ("correct_refusal_rate", "false_refusal_rate", "valid_citations_rate")
                if answers.get(k) is not None
            )
        )
    cited = metrics.get("answer_places")
    if cited:
        lines.append(
            f"ссылки ответа на место (evidence_hint), ответов {cited['answered']} из {cited['questions']}: "
            f"hit_rate={_fmt(cited['hit_rate'])}  recall={_fmt(cited['recall'])}; по категориям "
            + ", ".join(f"{c}={_fmt(r['hit_rate'])}/{_fmt(r['recall'])}" for c, r in cited["by_category"].items())
        )
    tools = metrics.get("tools")
    if tools:
        lines.append(
            f"внешние инструменты, вопросов {tools['questions']}: "
            + ", ".join(f"{k}={_fmt(v)}" for k, v in tools.items() if k != "questions" and v is not None)
        )
    elif "tools_skipped" in metrics:
        lines.append(f"внешние инструменты не оценивались: {metrics['tools_skipped']}")
    if not answers and "answers_skipped" in metrics:
        lines.append(f"ответы пропущены: {metrics['answers_skipped']}")
    return lines
