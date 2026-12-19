"""Планировщик запроса: последовательно вызывает сервисы и пишет логический трейс.

local_only:           поиск -> порог -> ответ
local_plus_external:  поиск -> решение (какие инструменты, с какими аргументами) -> внешние инструменты
                      (журнал -> вызов -> отбор) -> порог -> ответ

Идти ли наружу, решает ``mode`` запроса. Планировщик — конкретный класс с простой логикой; сменные части
(``ExternalTool``, ``Reranker``) приходят через интерфейсы ядра: за ними может быть и класс в этом же процессе,
и вызов микросервиса.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from inverum.answer.answerer import Answerer, loggable, refusal
from inverum.core.interfaces import ExternalTool, Reranker, Retriever, ToolPlan
from inverum.core.models import Answer, Chunk, ExternalReport, Mode, ScoredChunk
from inverum.core.observability import TraceRecorder, TraceSink, bind_context, get_logger, new_trace_id, traced, utc_now

log = get_logger(__name__)


@dataclass(frozen=True)
class SearchResult:
    hits: list[ScoredChunk]
    trace_id: str


@dataclass(frozen=True)
class ExternalServices:
    """Всё, что нужно для обращения наружу. Нет этого набора — внешний источник выключен."""

    tools: Sequence[ExternalTool]  # вызываются по порядку
    reranker: Reranker | None
    audit: TraceSink  # журнал того, что ушло наружу
    candidates: int = 30  # сколько фрагментов статей переоценивать: на CPU reranker — самый долгий шаг
    max_fragments: int = 3
    min_score: float = 0.03


class Planner:
    planned_by = "tools"  # кто решает, какие инструменты вызвать: здесь каждый инструмент сам (его ``plan``)

    def __init__(
        self,
        retriever: Retriever,
        answerer: Answerer,
        trace_sink: TraceSink,
        external: ExternalServices | None = None,
        k: int = 5,
        min_score: float = 0.0,
        log_payloads: bool = True,
        trace_header: Mapping[str, Any] | None = None,
    ) -> None:
        self.retriever = retriever
        self.answerer = answerer
        self.sink = trace_sink
        self.external = external
        self.k = k
        self.min_score = min_score  # τ_retrieval: порог оценки reranker-а у лучшего фрагмента; 0 — выключен
        self.log_payloads = log_payloads
        self.trace_header = dict(trace_header or {})

    # ---------- публичное ----------

    @traced
    def search(self, query: str, k: int | None = None, qid: str | None = None) -> SearchResult:
        """Режим search: только поиск, без LLM."""
        tid = new_trace_id()
        with bind_context(trace_id=tid, qid=qid):
            rec = self._recorder(tid, query, qid, mode="search")
            hits = self._retrieve(rec, query, k or self.k)
            rec.finish({"status": "search", "hits": len(hits)})
        return SearchResult(hits=hits, trace_id=tid)

    @traced
    def ask(self, query: str, qid: str | None = None, k: int | None = None, mode: Mode = "local_only") -> Answer:
        tid = new_trace_id()
        with bind_context(trace_id=tid, qid=qid):
            rec = self._recorder(tid, query, qid, mode="answer")
            hits: list[ScoredChunk] = []  # найденное отдаётся и при внутренней ошибке
            report: ExternalReport | None = None
            try:
                hits = self._retrieve(rec, query, k or self.k)
                if mode == "local_plus_external" and self.external is not None:
                    found, report = self._ask_external(rec, query, hits, self.external)
                    hits = hits + [h.model_copy(update={"rank": len(hits) + h.rank}) for h in found]
                reason = self._refusal_reason(rec, hits)
                answer = refusal(tid, reason, hits) if reason else self.answerer.answer(rec, query, hits)
            except Exception as e:  # ответ пользователю есть всегда, трейс пишется всегда
                log.error("answer_failed", exc_info=True)
                answer = Answer(status="error", text=f"Внутренняя ошибка: {type(e).__name__}", hits=hits, trace_id=tid)
            return self._finish(rec, answer.model_copy(update={"external": report}))

    # ---------- шаги ----------

    @traced
    def _retrieve(self, rec: TraceRecorder, query: str, k: int) -> list[ScoredChunk]:
        with rec.stage("retrieve") as s:
            hits = self.retriever.retrieve(query, k)
            s.set(
                retriever=self.retriever.name,
                k=k,
                top=[[h.chunk.chunk_id, round(h.score, 5), h.ranks] for h in hits],
            )
        return hits

    @traced(skip=("ext",))
    def _ask_external(
        self, rec: TraceRecorder, query: str, local: list[ScoredChunk], ext: ExternalServices
    ) -> tuple[list[ScoredChunk], ExternalReport]:
        """Решение, затем внешние инструменты по порядку. Сбой любого — только статус: локальный ответ от него
        не зависит."""
        found: list[ScoredChunk] = []
        reports: list[ExternalReport] = []
        with rec.stage("plan") as s:
            plans, info = self._plan_tools(query, local, ext.tools)
            s.set(by=self.planned_by, **info)
        with rec.stage("external") as s:
            steps: list[dict[str, Any]] = []
            for tool, plan in zip(ext.tools, plans, strict=True):
                hits, report, step = self._call_tool(rec, query, tool, plan, ext)
                found += [h.model_copy(update={"rank": len(found) + i}) for i, h in enumerate(hits, 1)]
                reports.append(report)
                steps.append(step)
            s.set(tools=steps)
        return found, combine(reports)

    @traced
    def _plan_tools(
        self, query: str, local: list[ScoredChunk], tools: Sequence[ExternalTool]
    ) -> tuple[list[ToolPlan | Exception], dict[str, Any]]:
        """Шаг «решение»: какие инструменты вызвать и с какими аргументами — план на каждый инструмент по порядку
        и сведения для трейса. Здесь каждый инструмент решает сам: правила у Википедии, извлекатель цитат у курса
        ЦБ (orchestrator = "native"). Наследник ``LangChainPlanner`` решает за все инструменты сразу (по умолчанию)."""
        plans: list[ToolPlan | Exception] = []
        for tool in tools:
            try:
                plans.append(tool.plan(query, local))
            except Exception as e:  # сбой подготовки — статус error у этого инструмента, остальные идут дальше
                log.error("external_step_failed", tool=tool.name, exc_info=True)
                plans.append(e)
        return plans, {}

    @traced(skip=("ext",))
    def _call_tool(
        self, rec: TraceRecorder, query: str, tool: ExternalTool, plan: ToolPlan | Exception, ext: ExternalServices
    ) -> tuple[list[ScoredChunk], ExternalReport, dict[str, Any]]:
        step: dict[str, Any] = {"tool": tool.name}
        if isinstance(plan, Exception):
            step.update(status="error", error=type(plan).__name__)
            return [], ExternalReport(status="error", detail=type(plan).__name__, name=tool.name), step
        try:
            if plan.args is None:
                step.update(status="skipped", reason=plan.detail)
                return [], ExternalReport(status="disabled", detail=plan.detail, name=tool.name), step
            step.update(
                **loggable("args", json.dumps(plan.args, ensure_ascii=False, sort_keys=True), self.log_payloads)
            )
            # запись до отправки: если журнал недоступен, наружу ничего не уходит
            sent = plan.sent if plan.sent is not None else plan.args
            ext.audit.write({"ts": utc_now(), "trace_id": rec.trace["trace_id"], "tool": tool.name, "sent": sent})
            result = tool.call(plan.args)
            hits = self._select(query, result.chunks, tool, ext)
            step.update(result=result.status, detail=result.detail, fragments=len(result.chunks),
                        top=[[h.chunk.chunk_id, round(h.score, 5)] for h in hits])  # fmt: skip
            detail = result.detail or (
                None if hits or result.status != "ok" else "в найденных статьях нет подходящих фрагментов"
            )
            report = ExternalReport(status=result.status, used=bool(hits), detail=detail, name=tool.name,
                                    args=plan.args)  # fmt: skip
            return hits, report, step
        except Exception as e:
            log.error("external_step_failed", tool=tool.name, exc_info=True)
            step.update(status="error", error=type(e).__name__)
            return [], ExternalReport(status="error", detail=type(e).__name__, name=tool.name), step

    @staticmethod
    @traced(skip=("ext",))
    def _select(query: str, chunks: list[Chunk], tool: ExternalTool, ext: ExternalServices) -> list[ScoredChunk]:
        """Статья целиком в контекст не идёт: остаются лучшие фрагменты. Без reranker-а — начала статей.
        Вычисленный факт (``tool.rerank = False``) идёт в контекст целиком."""
        if not tool.rerank:
            return [ScoredChunk(chunk=c, score=1.0, rank=i, retriever=tool.name) for i, c in enumerate(chunks, 1)]
        by_position = sorted(chunks, key=lambda c: c.seq)[: ext.candidates]  # поровну от каждой статьи, с начала
        candidates = [ScoredChunk(chunk=c, score=0.0, rank=i, retriever=tool.name)
                      for i, c in enumerate(by_position, 1)]  # fmt: skip
        if ext.reranker is not None and candidates:
            try:
                ranked = ext.reranker.rerank(query, candidates, ext.max_fragments)
                return [h for h in ranked if h.score >= ext.min_score]
            except Exception:
                log.error("rerank_skipped", reranker=ext.reranker.name, exc_info=True)
        return candidates[: ext.max_fragments]

    @traced
    def _refusal_reason(self, rec: TraceRecorder, hits: list[ScoredChunk]) -> Any:
        """Порог до LLM. Внешние фрагменты свой порог уже прошли, поэтому с ними отказа здесь нет."""
        if not hits:
            return "no_relevant_context"
        # при сбое reranker-а приходят оценки гибрида: с порогом их не сравнить
        if self.min_score <= 0 or (hits[0].chunk.origin == "local" and hits[0].retriever != self.retriever.name):
            return None
        with rec.stage("gate") as s:
            external = any(h.chunk.origin == "external" for h in hits)
            passed = external or hits[0].score >= self.min_score
            s.set(top_score=round(hits[0].score, 4), min_score=self.min_score, external=external, passed=passed)
        return None if passed else "low_relevance"

    # ---------- трейс ----------

    def _finish(self, rec: TraceRecorder, answer: Answer) -> Answer:
        total = rec.finish(
            {
                "status": answer.status,
                "refusal_reason": answer.refusal_reason,
                "citations": [c.chunk_id for c in answer.citations],
                "checks": answer.checks,
                **loggable("answer", answer.text or "", self.log_payloads),
            }
        )
        return answer.model_copy(update={"timings_ms": {**rec.stage_ms(), "total": total}})

    def _recorder(self, tid: str, query: str, qid: str | None, mode: str) -> TraceRecorder:
        text = loggable("text", query, self.log_payloads)
        return TraceRecorder(self.sink, tid, **self.trace_header, qid=qid, mode=mode, query=text)


_FAILURES = ("error", "timeout", "unavailable")


@traced
def combine(reports: list[ExternalReport]) -> ExternalReport:
    """Общий итог для контракта: ok — ответил хоть один инструмент; иначе первый сбой; иначе disabled.
    С одним инструментом итог совпадает с его отчётом."""
    if len(reports) == 1:
        return reports[0].model_copy(update={"name": None, "args": None, "tools": reports})
    statuses = [r.status for r in reports]
    status = "ok" if "ok" in statuses else next((x for x in statuses if x in _FAILURES), "disabled")
    detail = "; ".join(f"{r.name}: {r.detail}" for r in reports if r.detail) or None
    return ExternalReport(status=status, used=any(r.used for r in reports), detail=detail, tools=reports)
