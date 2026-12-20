"""HTML-страница эксперимента из его данных (metrics.json, per_query.jsonl, answers.jsonl).

Страница самодостаточная: один файл, стили встроены, без внешних библиотек и сети — открывается локально
и пересылается как есть. Строится в любой момент заново: данные эксперимента не меняются.
Здесь данные готовятся для показа; разметка и стили — шаблон ``templates/eval`` (``paths.templates``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from inverum.core.templates import Templates

STATUS_CLASS = {
    "answered": "good",
    "refused": "warn",
    "insufficient_evidence": "warn",
    "degraded": "warn",
    "error": "bad",
}
EXPECTED = {"answered": "ответ", "insufficient_evidence": "отказ", "error": "ошибка"}
META = ["label", "build_id", "questions", "llm", "prompt"]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _doc_rank(row: dict[str, Any]) -> int | None:
    return row.get("doc_rank", row.get("first_gold_rank"))  # first_gold_rank — в прогонах до 2026-12


def _table(by_retriever: dict[str, dict[str, Any]]) -> tuple[list[str], list[tuple[str, list[Any]]]]:
    """Столбцы и строки таблицы «ретривер × метрика»."""
    cols = list(next(iter(by_retriever.values())).keys()) if by_retriever else []
    return cols, [(name, [row[c] for c in cols]) for name, row in by_retriever.items()]


def _final(section: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """Итоговая выдача — последний ретривер цепочки (rerank, без переранжирования — hybrid): её видит LLM."""
    by_retriever = (section or {}).get("by_retriever") or {}
    if not by_retriever:
        return "", {}
    name = list(by_retriever)[-1]
    return name, by_retriever[name]


def _cards(m: dict[str, Any]) -> list[tuple[str, Any]]:
    """Карточки вверху отчёта — по итоговой выдаче; baseline и промежуточные ретриверы — в таблицах ниже."""
    cards = []
    name, row = _final(m.get("retrieval"))
    cards += [(f"{name} {key} (фрагмент)", row[key]) for key in ("hit@1", "hit@5") if key in row]
    for section, label in (("retrieval_docs", "документ"), ("retrieval_places", "место")):
        name, row = _final(m.get(section))
        cards += [(f"{name} {key} ({label})", row[key]) for key in ("hit@1", "recall@5", "mrr@10") if key in row]
    cited = m.get("answer_places") or {}
    cards += [(f"ссылки на место: {key}", cited[key]) for key in ("hit_rate", "recall") if cited.get(key) is not None]
    ans = m.get("answers") or {}
    for key, label in (("correct_refusal_rate", "верные отказы"), ("false_refusal_rate", "ложные отказы"),
                       ("valid_citations_rate", "валидные ссылки")):  # fmt: skip
        if ans.get(key) is not None:
            cards.append((label, ans[key]))
    return cards


def _hit_recall(docs: dict[str, Any] | None) -> dict[str, Any] | None:
    """Таблицы HitRate@5 / Recall@5 по ретриверам и категориям — для документов и для мест одинаково."""
    if not docs:
        return None
    table = docs["by_retriever"]
    cols, rows = _table(table)
    names = list(table)
    cats = docs.get("by_category") or {}
    categories = [
        {
            "name": c,
            "questions": r["questions"],
            "hit": [r["hit_rate@5"].get(n) for n in names],
            "recall": r["recall@5"].get(names[-1]),
        }
        for c, r in cats.items()
    ]
    return {
        "questions": docs["questions"],
        "places": docs.get("places"),
        "cols": cols,
        "rows": rows,
        "categories": categories if len(cats) > 1 else [],
        "category_headers": ["категория", "вопросов", *[f"{n} hit_rate@5" for n in names], f"{names[-1]} recall@5"],
    }


def _retrieval(m: dict[str, Any]) -> dict[str, Any] | None:
    retrieval = m.get("retrieval")
    if not retrieval:
        return None
    cols, rows = _table(retrieval["by_retriever"])
    return {"questions": retrieval.get("questions_resolved"), "cols": cols, "rows": rows}


def _contract(m: dict[str, Any]) -> dict[str, Any] | None:
    contract = m.get("contract_answers")
    if not contract:
        return None
    by_cat = contract.get("status_agreement_by_category") or {}
    return {
        "statuses": _json(contract["statuses"]),
        "agreement": contract["status_agreement"],
        "p50": contract["latency_ms_p50"],
        "max": contract["latency_ms_max"],
        "by_category": list(by_cat.items()) if len(by_cat) > 1 else [],
    }


def _tools(m: dict[str, Any], answers: list[dict[str, Any]]) -> dict[str, Any] | None:
    tools = m.get("tools")
    if not tools:
        return None
    cols = ["selection_precision", "selection_recall", "selection_exact", "value_in_answer"]
    rows = [
        {
            "qid": a["qid"],
            "expected": ", ".join(a["expected_tools"] or []) or "—",
            "ok": set(a["called_tools"]) == set(a["expected_tools"] or []),
            "called": ", ".join(a["called_tools"]) or "—",
            "args": _json(a["tool_args"]),
            "expected_value": a.get("expected_value") or "—",
            "in_answer": {True: "да", False: "нет"}.get(a.get("value_in_answer"), "—"),
            "reasons": "; ".join(f"{k}: {v}" for k, v in a["tool_details"].items()),
        }
        for a in answers
        if "called_tools" in a
    ]
    return {
        "questions": tools["questions"],
        "cols": cols,
        "scores": [tools[c] for c in cols],
        "grounding_rejected": tools["grounding_rejected"],
        "rows": rows,
    }


def _questions(per_query: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Ранги по вопросам у каждого ретривера; сначала худшие по основному (hybrid)."""
    if not per_query:
        return None
    qids = list(dict.fromkeys(r["qid"] for r in per_query))
    retrievers = list(dict.fromkeys(r["retriever"] for r in per_query))
    by = {(r["qid"], r["retriever"]): r for r in per_query}
    main = "hybrid" if "hybrid" in retrievers else retrievers[-1]
    rows = []
    for q in sorted(qids, key=lambda q: -(_doc_rank(by[(q, main)]) or 10_000)):
        ranks = []
        for r in retrievers:
            row = by[(q, r)]
            # цвет — по самому точному из известных рангов: цитата, место, документ
            rank = next((row[k] for k in ("fragment_rank", "place_rank") if k in row), _doc_rank(row))
            text = f"{_doc_rank(row) or 'нет'}"
            for key in ("place_rank", "fragment_rank"):
                if key in row:
                    text += f" / {row[key] or 'нет'}"
            ranks.append(
                {
                    "text": text,
                    "cls": "good" if rank == 1 else "warn" if rank and rank <= 5 else "bad",
                }
            )
        top = by[(q, main)]
        rows.append(
            {
                "qid": q,
                "query": by[(q, retrievers[0])]["query"],
                "ranks": ranks,
                "citation": top["top1_citation"],
                "snippet": top["top1_snippet"],
            }
        )
    return {"main": main, "retrievers": retrievers, "rows": rows}


def _answer(a: dict[str, Any]) -> dict[str, Any]:
    exp_status = a.get("expected_status")
    return {
        "qid": a["qid"],
        "category": a.get("category") or "",
        "query": a["query"],
        "expected": EXPECTED.get(exp_status or "", "ответ" if a["answerable"] else "отказ"),
        "mismatch": exp_status is not None and a["status"] != exp_status,
        "status": a["status"] + (f" ({a['refusal_reason']})" if a.get("refusal_reason") else ""),
        "status_class": STATUS_CLASS.get(a["status"], ""),
        "summary": (a.get("text") or "—")[:120],
        "text": a.get("text") or "",
        "citations": a["citations"],
        "reference_answer": a.get("reference_answer"),
        "evidence_hint": a.get("evidence_hint"),
        "quotes": a.get("evidence_quote") or [],
        "checks": ", ".join(f"{k}={v}" for k, v in (a.get("checks") or {}).items()),
        "places_cited": a.get("places_cited"),  # «1/2» — сколько мест evidence_hint процитировано
        "trace_id": a["trace_id"],
        "ms": a.get("ms"),
    }


def _view(
    exp_root: Path, m: dict[str, Any], per_query: list[dict[str, Any]], answers: list[dict[str, Any]]
) -> dict[str, Any]:
    ans = m.get("answers") or {}
    old = "statuses" in ans  # прогоны до 2026-12 со своим форматом gold
    return {
        "title": f"Оценка {m.get('run_name', '')} · {m.get('exp_id', exp_root.name)}",
        "meta": [(k, str(m[k])) for k in META if m.get(k)],
        "cards": _cards(m),
        "no_questions": m.get("no_questions"),
        "docs": _hit_recall(m.get("retrieval_docs")),
        "places": _hit_recall(m.get("retrieval_places")),
        "retrieval": _retrieval(m),
        "contract": _contract(m),
        "cited": m.get("answer_places"),
        "tools": _tools(m, answers),
        "tools_skipped": m.get("tools_skipped"),
        "problems": m.get("questions_problems") or [],
        "self_check": m.get("chunk_self"),
        "questions": _questions(per_query),
        "old_answers": {**ans, "statuses": _json(ans["statuses"])} if old else None,
        "answers_skipped": m.get("answers_skipped"),
        "answers": [_answer(a) for a in answers],
        "answers_heading": bool(m.get("contract_answers")) or not ans,  # иначе сводка — в «Ответах» выше
        "golden": any(a.get("category") for a in answers),
    }


def render_html(exp_root: Path, templates: Path) -> str:
    """Страница эксперимента ``exp_root``; ``templates`` — каталог шаблонов страницы (``templates/eval``)."""
    results = exp_root / "results"
    m = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    view = _view(exp_root, m, _read_jsonl(results / "per_query.jsonl"), _read_jsonl(results / "answers.jsonl"))
    return Templates(templates).render("experiment.html.j2", **view)


def write_html(exp_root: Path, templates: Path) -> Path:
    out = exp_root / "results" / "report.html"
    out.write_text(render_html(exp_root, templates), encoding="utf-8")
    return out
