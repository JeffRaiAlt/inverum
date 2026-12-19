"""Оценка в формате единого контракта (docs/contract.md §7).

Вход — golden dataset контракта, JSONL: ``{"id", "question", "mode", "expected_doc_ids", "expected_status",
"category", "reference_answer", "evidence_hint"}`` (кроме id и question всё необязательно) и наше необязательное
поле ``evidence_quote`` — дословный текст из ожидаемого документа (строка или список). С ним поиск оценивается
и до фрагмента: попал ли в выдачу именно тот фрагмент, где стоит ответ, а не любой фрагмент нужного документа.
Выход — ``run.jsonl`` по схеме ``POST /ask`` + ``latency_ms`` (через то же ядро и ту же функцию ``ask_view``,
что и сервис), а также поиск на уровне документов: HitRate@5 и Recall@5 по ``doc_id`` для каждого
ретривера — BM25 как baseline, dense, hybrid как итоговое решение. По ``evidence_hint`` («A-HR-006, п. 7.3–7.4»)
поиск оценивается и до места в документе — пункта, раздела, приложения (inverum.eval.places): те же
HitRate@5 и Recall@5, но по местам, а не по документам. Метрики дополнительно разбиваются по
``category`` (single_hop, multi_hop, ambiguous, unanswerable, external_source): общий итог прячет, например,
что multi_hop находит лишь часть документов. ``reference_answer`` и ``evidence_hint`` идут и в отчёт рядом с
ответом системы — для ручной сверки; автоматической оценки правильности ответа пока нет.
По ``expected_status`` считаются доли верных и ложных отказов, по проверкам ответа — доля корректных ссылок,
по местам ``evidence_hint`` — ведут ли ссылки ответа в нужное место документа (``answer_places``).

Наши вопросы лежат в том же golden dataset с категорией ``custom`` (например, на внешние инструменты);
в итоги «по контракту»
не входят: они видны отдельной строкой по категориям и в метриках инструментов (``expected_tools``,
``expected_value``).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from inverum.core.config import AppConfig
from inverum.core.errors import ConfigError
from inverum.core.interfaces import HintParser, Retriever
from inverum.core.models import Answer, Chunk, Mode
from inverum.core.observability import bind_context, get_logger, traced
from inverum.core.text import normalize_for_match
from inverum.eval.evaluator import EvalResult, Tick, no_tick
from inverum.eval.metrics import first_relevant_rank, hit_at_k, mean, reciprocal_rank
from inverum.eval.places import DocumentLines
from inverum.external.tool_args import GROUNDING
from inverum.pipeline.contract import ask_view, contract_doc_id
from inverum.pipeline.runtime import Runtime

log = get_logger(__name__)

K = 5  # метрики контракта — HitRate@5 / Recall@5
DEPTH = 10  # глубина для ранга первого релевантного документа и MRR@10
CEILING = 30  # Recall@30 — потолок reranker-а: он переставляет только 30 кандидатов гибрида


NO_CATEGORY = "без категории"
CUSTOM = "custom"  # наши вопросы в golden dataset сверх эталона эксперта: в итоги «по контракту» не входят


class Question(BaseModel):
    model_config = ConfigDict(extra="ignore")  # незнакомые поля не мешают
    id: str
    question: str
    mode: Mode = "local_only"
    expected_doc_ids: list[str] = []
    expected_status: Literal["answered", "insufficient_evidence", "error"] | None = None
    category: str | None = None
    reference_answer: str | None = None  # эталонный ответ: в отчёт для ручной сверки
    evidence_hint: str | None = None  # где ответ в документах, текстом: «A-HR-006, п. 7.3–7.4»
    evidence_quote: list[str] = []  # наше поле: дословный текст из expected_doc_ids -> оценка поиска до фрагмента
    expected_tools: list[str] | None = None  # наше поле: какие внешние инструменты вызвать; None — не оценивается
    expected_value: str | None = None  # наше поле: что должно стоять в ответе — например, результат инструмента

    @field_validator("evidence_quote", mode="before")
    @classmethod
    def _one_or_many(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value or []

    @property
    def group(self) -> str:
        return self.category or NO_CATEGORY


def load_questions(path: Path) -> list[Question]:
    """Golden dataset: один JSONL-файл, id вопросов уникальны."""
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if line.strip():
            try:
                items.append(Question.model_validate_json(line))
            except ValueError as e:
                raise ConfigError(f"{path}:{n}: {e}") from None
    seen: set[str] = set()
    repeated = sorted({q.id for q in items if q.id in seen or seen.add(q.id)})  # type: ignore[func-returns-value]
    if repeated:
        raise ConfigError(f"id вопросов повторяются в {path}: {', '.join(repeated)}")
    return items


@traced
def check_questions(questions: list[Question], chunks: list[Chunk]) -> list[dict[str, str]]:
    """Ссылки golden dataset на документы, которых нет в корпусе (опечатка, другой корпус, файл отброшен отбором).
    Такой вопрос всё равно оценивается, но заведомо не может набрать HitRate: об этом надо знать."""
    known = {contract_doc_id(str(c.meta.get("source_path", c.doc_id))) for c in chunks}
    problems = []
    for q in questions:
        for doc in q.expected_doc_ids:
            if doc not in known:
                problems.append({"id": q.id, "doc_id": doc, "problem": "нет в корпусе"})
        if q.expected_status == "insufficient_evidence" and q.expected_doc_ids:
            problems.append(
                {"id": q.id, "doc_id": ", ".join(q.expected_doc_ids), "problem": "отказ, но есть документы"}
            )
    for p in problems:
        log.warning("golden_question_problem", **p)
    return problems


def _doc_of(chunk: Chunk) -> str:
    return contract_doc_id(str(chunk.meta.get("source_path", chunk.doc_id)))


@dataclass(frozen=True)
class Evidence:
    """Фрагменты, где стоит цитата или место вопроса. Дубль того же текста в другом месте тоже засчитывается."""

    chunk_ids: frozenset[str]
    hashes: frozenset[str]

    def __call__(self, chunk: Chunk) -> bool:
        return chunk.chunk_id in self.chunk_ids or chunk.content_hash in self.hashes


@traced
def resolve_quotes(questions: list[Question], chunks: list[Chunk]) -> tuple[dict[str, Evidence], list[dict[str, str]]]:
    """evidence_quote -> фрагменты ожидаемых документов, где цитата стоит (сравнение после нормализации).
    Не найденная цитата — ошибка разметки, разбора или цитата на стыке двух фрагментов: она идёт в проблемы."""
    by_doc: dict[str, list[tuple[Chunk, str]]] = {}
    for c in chunks:
        by_doc.setdefault(_doc_of(c), []).append((c, normalize_for_match(c.text)))
    found: dict[str, Evidence] = {}
    problems: list[dict[str, str]] = []
    for q in questions:
        if not q.evidence_quote:
            continue
        if not q.expected_doc_ids:
            problems.append(
                {"id": q.id, "doc_id": "—", "problem": "evidence_quote без expected_doc_ids: не оценивается"}
            )
            continue
        pool = [x for doc in q.expected_doc_ids for x in by_doc.get(doc, [])]
        matched: list[Chunk] = []
        for quote in q.evidence_quote:
            norm = normalize_for_match(quote)
            hits = [c for c, text in pool if norm and norm in text]
            if not hits:
                short = quote if len(quote) <= 80 else quote[:80] + "…"
                problems.append({"id": q.id, "doc_id": ", ".join(q.expected_doc_ids),
                                 "problem": f"цитата не найдена: «{short}»"})  # fmt: skip
            matched += hits
        if matched:
            found[q.id] = Evidence(frozenset(c.chunk_id for c in matched), frozenset(c.content_hash for c in matched))
    for p in problems:
        log.warning("golden_question_problem", **p)
    return found, problems


@traced
def resolve_places(
    questions: list[Question], chunks: list[Chunk], parser: HintParser
) -> tuple[dict[str, list[Evidence]], list[dict[str, str]]]:
    """evidence_hint -> места в ожидаемых документах, у каждого — фрагменты, где оно стоит. Подсказку разбирает
    ``parser`` (стиль набора, eval/hints), место в тексте ищет ``DocumentLines`` (eval/places, общий).
    Как с цитатами: не найденное место и не разобранный текст подсказки — в проблемы, в метрику не идут.
    Вопрос без мест («A-SUP-017» — только документ) по местам не оценивается."""
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(_doc_of(c), []).append(c)
    documents: dict[str, DocumentLines] = {}  # строки документа собираются один раз на все вопросы
    found: dict[str, list[Evidence]] = {}
    problems: list[dict[str, str]] = []
    for q in questions:
        if not q.evidence_hint or not q.expected_doc_ids:
            continue
        parsed = parser.parse(q.evidence_hint, q.expected_doc_ids)
        problems += [{"id": q.id, "doc_id": ", ".join(q.expected_doc_ids),
                      "problem": f"в evidence_hint не разобрано: «{text}»"} for text in parsed.unparsed]  # fmt: skip
        located: list[Evidence] = []
        for place in parsed.places:
            if place.doc_id not in by_doc:
                continue  # документа нет в корпусе: об этом уже говорит check_questions
            doc = documents.setdefault(place.doc_id, DocumentLines(by_doc[place.doc_id]))
            ids = doc.locate(place)
            if not ids:
                problems.append({"id": q.id, "doc_id": place.doc_id, "problem": f"место не найдено: {place.label}"})
                continue
            hashes = frozenset(c.content_hash for c in by_doc[place.doc_id] if c.chunk_id in ids)
            located.append(Evidence(frozenset(ids), hashes))
        if located:
            found[q.id] = located
    for p in problems:
        log.warning("golden_question_problem", **p)
    return found, problems


def _mean_by(rows: list[tuple[str, float]]) -> dict[str, float]:
    groups: dict[str, list[float]] = {}
    for key, value in rows:
        groups.setdefault(key, []).append(value)
    return {key: mean(values) for key, values in groups.items()}


def _categories(questions: list[Question]) -> dict[str, dict[str, Any]]:
    """Заготовка разбивки по категориям: число вопросов и пустые таблицы метрик по ретриверам."""
    table: dict[str, dict[str, Any]] = {}
    for q in questions:
        table.setdefault(q.group, {"questions": 0, "hit_rate@5": {}, "recall@5": {}})
        table[q.group]["questions"] += 1
    return table


def _add_categories(
    table: dict[str, dict[str, Any]], name: str, questions: list[Question], hit5: list[float], recall5: list[float]
) -> None:
    """Средние HitRate@5 и Recall@5 ретривера ``name`` по категориям вопросов."""
    groups = [q.group for q in questions]
    for metric, values in (("hit_rate@5", hit5), ("recall@5", recall5)):
        for cat, v in _mean_by(list(zip(groups, values, strict=True))).items():
            table[cat][metric][name] = v


@traced
def retrieval(
    questions: list[Question],
    retrievers: dict[str, Retriever],
    result: EvalResult,
    tick: Tick = no_tick,
    evidence: dict[str, Evidence] | None = None,
    places: dict[str, list[Evidence]] | None = None,
    ks: list[int] | tuple[int, ...] = (1, 3, 5),
    mrr_k: int = DEPTH,
) -> None:
    """Поиск по doc_id (метрики контракта), для вопросов с найденными местами — до места (пункта, раздела),
    для вопросов с найденной цитатой — до фрагмента: Hit@k и MRR. Один запрос к ретриверу на вопрос:
    все оценки считаются по одной выдаче. Метрики по местам устроены как по документам: HitRate@5 — в top-5
    есть хоть одно место, Recall@5 — доля мест вопроса, найденных в top-5."""
    evidence = evidence or {}
    places = places or {}
    depth = max([*ks, mrr_k])
    fragments: dict[str, dict[str, float | None]] = {}
    graded = [q for q in questions if q.expected_doc_ids]
    table: dict[str, dict[str, float | None]] = {}
    by_category = _categories(graded)
    placed = [q for q in graded if q.id in places]
    place_table: dict[str, dict[str, float | None]] = {}
    place_by_category = _categories(placed)
    for name, retriever in retrievers.items():
        hit1, hit5, recall5, recall30, rr = [], [], [], [], []
        place_hit1, place_hit5, place_recall5, place_rr = [], [], [], []
        fragment_ranks: list[int | None] = []
        for q in graded:
            with bind_context(qid=q.id):
                hits = retriever.retrieve(q.question, max(CEILING, depth))
            tick()
            docs = [_doc_of(h.chunk) for h in hits[:CEILING]]  # с повторами: ранг — по фрагментам, как в retrieved
            fragment_rank = first_relevant_rank(hits[:depth], evidence[q.id]) if q.id in evidence else None
            if q.id in evidence:
                fragment_ranks.append(fragment_rank)
            place_row: dict[str, Any] = {}
            if q.id in places:  # ранг первого фрагмента из любого места и доля мест, попавших в top-5
                where = places[q.id]
                place_rank = first_relevant_rank(hits[:DEPTH], lambda c: any(p(c) for p in where))
                place_hit1.append(hit_at_k(place_rank, 1))
                place_hit5.append(hit_at_k(place_rank, K))
                place_recall5.append(sum(any(p(h.chunk) for h in hits[:K]) for p in where) / len(where))
                place_rr.append(reciprocal_rank(place_rank, DEPTH))
                place_row = {"place_rank": place_rank, "place_recall@5": round(place_recall5[-1], 3)}
            expected = set(q.expected_doc_ids)
            rank = next((i for i, d in enumerate(docs[:DEPTH], 1) if d in expected), None)
            top5 = set(docs[:K])
            hit1.append(1.0 if rank == 1 else 0.0)
            hit5.append(1.0 if rank is not None and rank <= K else 0.0)
            recall5.append(len(expected & top5) / len(expected))
            recall30.append(len(expected & set(docs)) / len(expected))
            rr.append(1.0 / rank if rank else 0.0)
            result.per_query.append(
                {
                    "qid": q.id,
                    "query": q.question,
                    "category": q.group,
                    "retriever": name,
                    "doc_rank": rank,
                    **place_row,
                    **({"fragment_rank": fragment_rank} if q.id in evidence else {}),
                    "hit@1": hit1[-1],
                    "hit@5": hit5[-1],
                    "recall@5": round(recall5[-1], 3),
                    "expected": ", ".join(q.expected_doc_ids),
                    "top1_citation": docs[0] if docs else None,
                    "top1_snippet": ", ".join(dict.fromkeys(docs[:K])),
                }
            )
        table[name] = {
            "hit_rate@5": mean(hit5),
            "recall@5": mean(recall5),
            "hit@1": mean(hit1),
            f"mrr@{DEPTH}": mean(rr),
            f"recall@{CEILING}": mean(recall30),
        }
        if fragment_ranks:
            fragments[name] = {
                **{f"hit@{k}": mean([hit_at_k(r, k) for r in fragment_ranks]) for k in sorted(ks)},
                f"mrr@{mrr_k}": mean([reciprocal_rank(r, mrr_k) for r in fragment_ranks]),
            }
        _add_categories(by_category, name, graded, hit5, recall5)
        if placed:
            place_table[name] = {
                "hit_rate@5": mean(place_hit5),
                "recall@5": mean(place_recall5),
                "hit@1": mean(place_hit1),
                f"mrr@{DEPTH}": mean(place_rr),
            }
            _add_categories(place_by_category, name, placed, place_hit5, place_recall5)
    result.metrics["retrieval_docs"] = {
        "questions": len(graded),
        "k": K,
        "by_retriever": table,
        "by_category": by_category,
    }
    if placed:  # та же форма, что у retrieval_docs: отчёт показывает их одной разметкой
        result.metrics["retrieval_places"] = {
            "questions": len(placed),
            "places": sum(len(places[q.id]) for q in placed),
            "k": K,
            "by_retriever": place_table,
            "by_category": place_by_category,
        }
    if fragments:
        result.metrics["retrieval"] = {
            "questions_with_quote": sum(1 for q in questions if q.evidence_quote),
            "questions_resolved": sum(1 for q in graded if q.id in evidence),
            "by_retriever": fragments,
        }


@traced
def answers(
    questions: list[Question],
    runtime: Runtime,
    cfg: AppConfig,
    out: Path,
    result: EvalResult,
    tick: Tick = no_tick,
    places: dict[str, list[Evidence]] | None = None,
) -> None:
    """Прогон вопросов через ядро -> run.jsonl по схеме POST /ask. ``places`` — места из ``resolve_places``:
    по ним проверяется, куда ведут ссылки ответа."""
    places = places or {}
    cited: list[tuple[str, float, float]] = []  # (категория, ссылка хоть в одно место, доля мест со ссылкой)
    statuses: dict[str, int] = {}
    agree: list[float] = []
    agree_by: list[tuple[str, float]] = []
    outcomes: list[tuple[str | None, str, bool]] = []  # (ожидаемый статус, статус ответа, ссылки корректны)
    tool_rows: list[dict[str, Any]] = []
    with out.open("w", encoding="utf-8") as f:
        for q in questions:
            t0 = time.perf_counter()
            answer = runtime.planner.ask(q.question, qid=q.id, k=K, mode=q.mode)
            view = ask_view(answer, cfg, q.mode)
            latency = int((time.perf_counter() - t0) * 1000)
            tick()
            row = {"id": q.id, "question": q.question, **view, "latency_ms": latency}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            same = 1.0 if view["status"] == q.expected_status else 0.0
            if q.expected_status:
                agree_by.append((q.group, same))
            if q.category != CUSTOM:  # итоги «по контракту» — только по эталонным вопросам
                statuses[view["status"]] = statuses.get(view["status"], 0) + 1
                outcomes.append((q.expected_status, view["status"], answer.checks.get("citations_exist") == "ok"))
                if q.expected_status:
                    agree.append(same)
            place_row: dict[str, Any] = {}
            if q.id in places and answer.status == "answered":
                hit, share = cited_places(answer, places[q.id])
                cited.append((q.group, hit, share))
                place_row = {"places_cited": f"{round(share * len(places[q.id]))}/{len(places[q.id])}"}
            tools = tool_row(q, answer) if q.expected_tools is not None or q.expected_value else {}
            if tools:
                tool_rows.append(tools)
            result.answers.append(
                {
                    "qid": q.id,
                    "query": q.question,
                    "category": q.group,
                    "expected_status": q.expected_status,
                    "expected_doc_ids": q.expected_doc_ids,
                    "reference_answer": q.reference_answer,
                    "evidence_hint": q.evidence_hint,
                    "evidence_quote": q.evidence_quote,
                    "answerable": q.expected_status != "insufficient_evidence",
                    "status": view["status"],
                    "refusal_reason": answer.refusal_reason,
                    "text": view["answer"],
                    "citations": [f"{s['doc_id']}: {s.get('citation') or ''}" for s in view["sources"]],
                    "checks": answer.checks,
                    "trace_id": answer.trace_id,
                    "ms": latency,
                    **place_row,
                    **tools,
                }
            )
    latencies = sorted(a["ms"] for a in result.answers)
    result.metrics["contract_answers"] = {
        "questions": len(questions),
        "statuses": statuses,
        "status_agreement": mean(agree) if agree else None,  # совпадение с expected_status
        "status_agreement_by_category": _mean_by(agree_by),
        "latency_ms_p50": latencies[len(latencies) // 2] if latencies else None,
        "latency_ms_max": latencies[-1] if latencies else None,
    }
    result.metrics["answers"] = refusal_metrics(outcomes)
    if cited:
        result.metrics["answer_places"] = answer_place_metrics(cited, places, questions)
    if tool_rows:
        if cfg.external.enabled:
            result.metrics["tools"] = tool_metrics(tool_rows)
        else:
            result.metrics["tools_skipped"] = "external.tools пуст: инструменты не вызывались"


def cited_places(answer: Answer, places: list[Evidence]) -> tuple[float, float]:
    """Куда ведут ссылки ответа: есть ли ссылка хоть в одно место вопроса и какая доля мест процитирована.
    Ссылка — фрагмент из ``answer.citations``; дубль того же текста в другом месте тоже засчитывается."""
    by_id = {h.chunk.chunk_id: h.chunk for h in answer.hits}
    chunks = [by_id[c.chunk_id] for c in answer.citations if c.chunk_id in by_id]
    covered = [any(place(c) for c in chunks) for place in places]
    return (1.0 if any(covered) else 0.0), sum(covered) / len(places)


def answer_place_metrics(
    cited: list[tuple[str, float, float]], places: dict[str, list[Evidence]], questions: list[Question]
) -> dict[str, Any]:
    """HitRate и Recall ссылок ответа по местам — как у поиска, только вместо top-5 — процитированные фрагменты.
    Считаются по ответам со статусом answered: у отказа ссылок нет, его оценивают метрики отказов."""
    graded = sum(1 for q in questions if q.id in places)
    by_category = {
        cat: {"hit_rate": hit, "recall": _mean_by([(c, r) for c, _, r in cited])[cat]}
        for cat, hit in _mean_by([(c, h) for c, h, _ in cited]).items()
    }
    return {
        "questions": graded,  # вопросов с найденными местами
        "answered": len(cited),  # из них с ответом: по ним и метрики
        "hit_rate": mean([h for _, h, _ in cited]),
        "recall": mean([r for _, _, r in cited]),
        "by_category": by_category,
    }


def tool_row(q: Question, answer: Answer) -> dict[str, Any]:
    """Что вызвано и что отклонено проверкой привязки — по отчётам инструментов в ответе."""
    reports = answer.external.tools if answer.external else []
    row: dict[str, Any] = {
        "expected_tools": q.expected_tools,
        "called_tools": sorted({r.name for r in reports if r.args is not None and r.name}),
        "tool_args": {r.name: r.args for r in reports if r.args is not None and r.name},
        "grounding_rejected": [r.name for r in reports if (r.detail or "").startswith(GROUNDING)],
        "tool_details": {r.name: r.detail for r in reports if r.detail and r.name},
    }
    if q.expected_value:
        text = normalize_for_match(answer.text or "")
        row["expected_value"] = q.expected_value
        row["value_in_answer"] = normalize_for_match(q.expected_value) in text
    return row


def tool_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Выбор инструментов (точность и полнота по вызовам), точное совпадение набора, отклонения проверкой
    привязки и доля ответов, где стоит ожидаемое значение."""
    graded = [r for r in rows if r["expected_tools"] is not None]
    called = sum(len(r["called_tools"]) for r in graded)
    expected = sum(len(r["expected_tools"]) for r in graded)
    right = sum(len(set(r["called_tools"]) & set(r["expected_tools"])) for r in graded)
    valued = [r for r in rows if "value_in_answer" in r]

    def ratio(a: int, b: int) -> float | None:
        return round(a / b, 4) if b else None

    return {
        "questions": len(rows),
        "selection_precision": ratio(right, called),
        "selection_recall": ratio(right, expected),
        "selection_exact": ratio(
            sum(1 for r in graded if set(r["called_tools"]) == set(r["expected_tools"])), len(graded)
        ),  # fmt: skip
        "grounding_rejected": sum(len(r["grounding_rejected"]) for r in rows),
        "value_in_answer": ratio(sum(1 for r in valued if r["value_in_answer"]), len(valued)),
    }


def refusal_metrics(outcomes: list[tuple[str | None, str, bool]]) -> dict[str, Any]:
    """Отказы по expected_status: верный — отказ там, где ответа в документах нет; ложный — отказ там, где он есть.
    Корректные ссылки — среди всех ответов со статусом answered."""

    def share(rows: list[tuple[str | None, str, bool]], cond: Callable[[tuple[str | None, str, bool]], bool]) -> Any:
        return round(sum(1 for r in rows if cond(r)) / len(rows), 4) if rows else None

    refusal = "insufficient_evidence"
    answerable = [r for r in outcomes if r[0] == "answered"]
    unanswerable = [r for r in outcomes if r[0] == refusal]
    answered = [r for r in outcomes if r[1] == "answered"]
    return {
        "questions": len(outcomes),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "correct_refusal_rate": share(unanswerable, lambda r: r[1] == refusal),
        "false_refusal_rate": share(answerable, lambda r: r[1] == refusal),
        "valid_citations_rate": share(answered, lambda r: r[2]),
    }
