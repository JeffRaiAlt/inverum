"""Ответ по готовым фрагментам: context -> llm -> validate -> Answer. Порядок всего запроса — в ``planner``."""

from __future__ import annotations

from typing import Any, Mapping

from inverum.answer.context import ContextBuilder, Source
from inverum.answer.payload import AnswerPayload, BadPayload, parse_payload
from inverum.answer.prompts import PromptTemplate
from inverum.answer.validators import Validator, cited_numbers, misplaced_quotes
from inverum.core.errors import LLMBadRequest, LLMError, LLMUnavailable
from inverum.core.hashing import sha1_text
from inverum.core.interfaces import GenParams, LLMClient, Message
from inverum.core.models import Answer, Citation, LLMFailure, RefusalReason, ScoredChunk
from inverum.core.observability import TraceRecorder, get_logger, traced

log = get_logger(__name__)

REFUSAL_TEXT = "В найденных документах нет сведений для ответа на этот вопрос."
DEGRADED_TEXT = "Генерация ответа сейчас недоступна. Ниже — найденные фрагменты документов."


def loggable(key: str, text: str, log_payloads: bool) -> dict[str, str]:
    """Тексты — открыто только при log_payloads, иначе хэш (artifacts_and_logging §6.5)."""
    return {key: text} if log_payloads else {f"{key}_sha1": sha1_text(text)}


def refusal(tid: str, reason: RefusalReason, hits: list[ScoredChunk]) -> Answer:
    return Answer(status="refused", text=REFUSAL_TEXT, refusal_reason=reason, hits=hits, trace_id=tid)


class Answerer:
    def __init__(
        self,
        llm: LLMClient | None,
        prompt: PromptTemplate,
        context_builder: ContextBuilder,
        validators: Mapping[str, Validator],
        external_prompt: PromptTemplate | None = None,
        gen_params: GenParams | None = None,
        log_payloads: bool = True,
    ) -> None:
        self.llm = llm
        self.prompt = prompt
        self.external_prompt = external_prompt or prompt  # когда среди фрагментов есть внешние
        self.context_builder = context_builder
        self.validators = dict(validators)
        self.gen_params = gen_params or GenParams()
        self.log_payloads = log_payloads

    @traced
    def answer(self, rec: TraceRecorder, query: str, hits: list[ScoredChunk]) -> Answer:
        """Ответ LLM по найденным фрагментам."""
        tid = rec.trace["trace_id"]
        with rec.stage("context") as s:
            sources = self.context_builder.build(hits)
            s.set(sources={str(src.n): src.hit.chunk.chunk_id for src in sources})

        prompt = self.external_prompt if any(h.chunk.origin == "external" for h in hits) else self.prompt
        if self.llm is None:
            return self._degraded(tid, hits, "llm_not_configured")

        failed: Answer | None = None  # результат пишется после закрытия стадии, иначе её не будет в трейсе
        with rec.stage("llm") as s:
            s.set(model=self.llm.model, prompt=prompt.id)
            try:
                messages = prompt.render(query, sources)
                payload, attempts = self._generate(messages, s.set)
                payload, repaired = self._fix_numbers(messages, payload, _texts(sources), s.set)
                s.set(attempts=attempts + repaired, answerable=payload.answerable)
            except LLMUnavailable as e:
                s.set(status="error", error=str(e), kind=e.kind)
                failed = self._degraded(tid, hits, "llm_unavailable", _failure(e))
            except LLMBadRequest as e:  # провайдер отклонил запрос: ключ, модель, параметры
                s.set(status="error", error=str(e), kind=e.kind)
                failed = Answer(status="error", text=DEGRADED_TEXT, refusal_reason="llm_bad_output", hits=hits,
                                llm_error=_failure(e), trace_id=tid)  # fmt: skip
            except BadPayload as e:  # провайдер ответил, но не по схеме
                s.set(status="error", error=str(e))
                failed = Answer(
                    status="error", text=DEGRADED_TEXT, refusal_reason="llm_bad_output", hits=hits, trace_id=tid
                )
        if failed is not None:
            return failed

        if not payload.answerable:
            refused = refusal(tid, "not_in_sources", hits)
            if payload.missing:
                refused = refused.model_copy(update={"text": f"{REFUSAL_TEXT} Не найдено: {payload.missing}"})
            return refused

        with rec.stage("validate") as s:
            texts = _texts(sources)
            checks = {name: check(payload, texts) for name, check in self.validators.items()}
            s.set(checks=checks)

        return Answer(
            status="answered",
            text=payload.answer,
            citations=self._citations(payload, sources),
            hits=hits,
            checks=checks,
            trace_id=tid,
        )

    @traced
    def _generate(self, messages: list[Message], record: Any) -> tuple[AnswerPayload, int]:
        """Вызов LLM; при некорректном JSON — одна повторная попытка с указанием ошибки."""
        assert self.llm is not None
        result = self.llm.complete(messages, self.gen_params)
        record(
            tokens=result.usage,
            finish_reason=result.finish_reason,
            **loggable("response", result.text, self.log_payloads),
        )
        try:
            return parse_payload(result.text), 1
        except BadPayload as e:
            log.warning("llm_bad_json", error=str(e))
            repair = [
                *messages,
                Message("assistant", result.text),
                Message("user", f"Ответ не прошёл проверку: {e}. Верни только JSON-объект по схеме из инструкции."),
            ]
            result = self.llm.complete(repair, self.gen_params)
            record(**loggable("response_retry", result.text, self.log_payloads))
            return parse_payload(result.text), 2

    @traced
    def _fix_numbers(
        self, messages: list[Message], payload: AnswerPayload, texts: Mapping[int, str], record: Any
    ) -> tuple[AnswerPayload, int]:
        """Цитата под чужим номером — одна повторная попытка с точным указанием, где какая цитата.

        Номера в тексте ответа по цитатам не исправить: модель путает их по-своему, поэтому исправляет она сама.
        Если и вторая попытка не удалась, остаётся первый ответ, а проверка quotes_in_sources покажет ошибку."""
        wrong = misplaced_quotes(payload, texts) if payload.answerable else []
        if not wrong:
            return payload, 0
        assert self.llm is not None
        hints = "\n".join(f"- цитата «{q[:120]}» — из источника [{actual}], а указана как [{given}]"
                          for given, actual, q in wrong)  # fmt: skip
        repair = [
            *messages,
            Message("assistant", payload.model_dump_json()),
            Message(
                "user",
                "Номера ссылок перепутаны:\n" + hints + "\nНомер ссылки — число в квадратных скобках перед текстом "
                "источника, а не порядковый номер ссылки в ответе. Исправь номера и в тексте ответа, и в citations. "
                "Верни только JSON-объект по схеме из инструкции.",
            ),
        ]
        log.warning("answer_citation_numbers", misplaced=len(wrong))
        result = self.llm.complete(repair, self.gen_params)
        record(
            citation_repair=[[g, a] for g, a, _ in wrong], **loggable("response_fixed", result.text, self.log_payloads)
        )
        try:
            return parse_payload(result.text), 1
        except BadPayload as e:
            log.warning("llm_bad_json", error=str(e), stage="citation_repair")
            return payload, 1

    # ---------- сборка результата ----------

    @staticmethod
    @traced
    def _citations(payload: AnswerPayload, sources: list[Source]) -> list[Citation]:
        by_n = {src.n: src for src in sources}
        quotes: dict[int, str | None] = {}
        for c in payload.citations:
            if c.source in by_n:
                quotes.setdefault(c.source, c.quote)
        for n in cited_numbers(payload.answer or ""):
            if n in by_n:
                quotes.setdefault(n, None)
        out = []
        for n in sorted(quotes):
            chunk = by_n[n].hit.chunk
            out.append(
                Citation(
                    n=n,
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    citation=by_n[n].citation,
                    quote=quotes[n],
                    source_path=str(chunk.meta.get("source_path", "")),
                )
            )
        return out

    @staticmethod
    def _degraded(tid: str, hits: list[ScoredChunk], reason: str, error: LLMFailure | None = None) -> Answer:
        log.warning("answer_degraded", reason=reason)
        return Answer(status="degraded", text=DEGRADED_TEXT, refusal_reason="llm_unavailable", hits=hits,
                      llm_error=error, trace_id=tid)  # fmt: skip


def _failure(e: LLMError) -> LLMFailure:
    return LLMFailure(kind=e.kind, reason=str(e), hint=e.hint)


def _texts(sources: list[Source]) -> dict[int, str]:
    """Тексты источников по номерам [n] — для проверки цитат."""
    return {src.n: src.hit.chunk.text for src in sources}
