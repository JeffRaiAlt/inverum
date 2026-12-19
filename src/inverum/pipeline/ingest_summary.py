"""Сводка разбора документов: данные для ``ingest_report.json`` и текст для консоли ``inverum build``."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from inverum.core.models import Chunk, Document

# Итог по файлу: каждый найденный файл попадает ровно в одну строку.
OUTCOMES = {
    "keep": "в индекс",
    "duplicate": "точные копии",
    "quarantine": "в карантине",
    "skip": "пропущено",
    "drop": "исключено решением",
    "failed": "с ошибкой",
}
BLOCKS = {
    "paragraph": "абзацы",
    "heading": "заголовки",
    "list_item": "пункты списков",
    "table": "таблицы",
    "figure": "рисунки",
    "caption": "подписи",
    "code": "код",
    "footnote": "сноски",
    "unknown": "прочее",
}
MAX_LISTED = 10


def summarize(
    trace: Sequence[Mapping[str, Any]],
    documents: Sequence[Document],
    chunks: Sequence[Chunk],
    checks: Mapping[str, Any],
    seconds: float,
) -> dict[str, Any]:
    tokens = [int(c.meta.get("tokens", {}).get("embed", 0)) for c in chunks]
    return {
        "seconds": round(seconds, 1),
        "files": len(trace),
        "formats": dict(Counter(r["format"] for r in trace if r.get("format")).most_common()),
        "outcomes": dict(Counter(r["triage_status"] for r in trace)),
        "not_indexed": [
            {"path": r["path"], "status": r["triage_status"], "reason": r.get("triage_reason")}
            for r in trace
            if r["triage_status"] != "keep"
        ],
        "blocks": dict(Counter(b.type.value for d in documents for b in d.blocks).most_common()),
        "documents": len(documents),
        "chunks": len(chunks),
        "chunk_tokens": {"mean": round(sum(tokens) / len(tokens)) if tokens else 0, "max": max(tokens, default=0)},
        "documents_without_chunks": list(checks["warnings"]["documents_without_chunks"]),
        "check_errors": {name: len(found) for name, found in checks["errors"].items() if found},
    }


def _listed(items: Sequence[str]) -> list[str]:
    rest = len(items) - MAX_LISTED
    return [*items[:MAX_LISTED], *([f"… и ещё {rest}, полный список в ingest_report.json"] if rest > 0 else [])]


def format_summary(s: Mapping[str, Any]) -> str:
    formats = ", ".join(f"{name}: {n}" for name, n in s["formats"].items())
    rows = [("файлов найдено", f"{s['files']}" + (f" ({formats})" if formats else ""))]
    rows += [(title, str(s["outcomes"][key])) for key, title in OUTCOMES.items() if s["outcomes"].get(key)]
    blocks = ", ".join(f"{BLOCKS.get(name, name)}: {n}" for name, n in s["blocks"].items())
    rows.append(("блоков", f"{sum(s['blocks'].values())}" + (f" ({blocks})" if blocks else "")))
    tokens = s["chunk_tokens"]
    rows.append(("фрагментов", f"{s['chunks']} (токенов в среднем {tokens['mean']}, максимум {tokens['max']})"))
    errors = ", ".join(f"{name}: {n}" for name, n in s["check_errors"].items())
    rows.append(("проверка корпуса", f"ОШИБКИ — {errors}" if errors else "без ошибок"))

    width = max(len(title) for title, _ in rows)
    lines = [f"Разбор документов завершён за {s['seconds']:.1f} с"]
    lines += [f"  {title:<{width}}  {value}" for title, value in rows]
    notes = [
        ("Не вошли в индекс:", [f"{r['path']} — {OUTCOMES[r['status']]}: {r['reason']}" for r in s["not_indexed"]]),
        ("Без фрагментов (нет текста):", s["documents_without_chunks"]),
    ]
    for title, items in notes:
        if items:
            lines += [f"  {title}", *(f"    {item}" for item in _listed(items))]
    return "\n".join(lines)
