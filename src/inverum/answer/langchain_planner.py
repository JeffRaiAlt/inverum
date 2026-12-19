"""Решение о внешних инструментах через LangChain (``external.orchestrator = "langchain"``, по умолчанию).

Решение принимает модель за один вызов со встроенным вызовом функций (``bind_tools``): она сама выбирает
инструменты и пишет аргументы. Описания инструментов — схемы функций в формате OpenAI, промпт —
``ChatPromptTemplate`` (prompts/tools/langchain). Без LangChain (``orchestrator = "native"``) ``Planner``
спрашивает каждый инструмент отдельно: Википедия берёт термины правилами, курс ЦБ — цитаты у LLM по своему промпту.

Меняется только шаг «решение» (``_plan_tools``). Исполнение общее: журнал до отправки, вызов, отбор фрагментов,
статусы контракта. Поэтому два варианта сравниваются честно: ``inverum eval --set external.orchestrator=native``.

Модель не может отправить наружу то, чего нет в вопросе: каждый ``Route`` проверяет её аргументы той же защитой,
что и без LangChain. Описания строят модули инструментов (``langchain_route`` в external/wikipedia.py
и external/cbr_rate.py), связывает ``pipeline.factory.ROUTES``. Новый инструмент — ещё одна функция там же.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from inverum.answer.answerer import loggable
from inverum.answer.planner import Planner
from inverum.core.interfaces import TOOL_FRAGMENTS, ExternalTool, Route, ToolPlan
from inverum.core.models import ScoredChunk
from inverum.core.observability import get_logger, traced

log = get_logger(__name__)

PROMPT = Path("prompts/tools/langchain")  # system.j2 и user.j2, шаблоны jinja2


def load_prompt(path: Path = PROMPT) -> ChatPromptTemplate:
    system, user = ((path / name).read_text(encoding="utf-8") for name in ("system.j2", "user.j2"))
    return ChatPromptTemplate.from_messages([("system", system), ("human", user)], template_format="jinja2")


class LangChainPlanner(Planner):
    """``Planner``, у которого решение о внешних инструментах принимает модель через LangChain ``bind_tools``.
    ``chat`` — чат-модель LangChain (``ChatOpenAI`` к тому же API, что и ответ), ``routes`` — описания
    инструментов для модели по имени."""

    planned_by = "langchain"

    def __init__(
        self, *args: Any, chat: Any, routes: Mapping[str, Route], today: Callable[[], date] = date.today, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        tools: Sequence[ExternalTool] = self.external.tools if self.external is not None else ()
        self.routes = {t.name: routes[t.name] for t in tools if t.name in routes}
        self.model = chat.bind_tools([r.schema for r in self.routes.values()])
        self.prompt = load_prompt()
        self.today = today

    @traced
    def _plan_tools(
        self, query: str, local: list[ScoredChunk], tools: Sequence[ExternalTool]
    ) -> tuple[list[ToolPlan | Exception], dict[str, Any]]:
        found = [h for h in local if h.chunk.origin == "local"][:TOOL_FRAGMENTS]
        fragments = [{"n": i, "citation": h.chunk.meta.get("citation") or h.chunk.chunk_id, "text": h.chunk.text}
                     for i, h in enumerate(found, 1)]  # fmt: skip
        messages = self.prompt.invoke(
            {"question": query, "fragments": fragments, "today": self.today().strftime("%d.%m.%Y")}
        )
        try:
            reply = self.model.invoke(messages)
        except Exception as e:  # модель недоступна или ответила не по схеме: наружу не идём, локальный ответ есть
            log.warning("langchain_plan_failed", reason=f"{type(e).__name__}: {e}")
            failed = ToolPlan(None, f"модель не ответила: {type(e).__name__}")
            return [failed for _ in tools], {"error": type(e).__name__}
        calls: dict[str, Mapping[str, Any]] = {}
        for call in reply.tool_calls:  # два вызова одного инструмента — берётся первый
            calls.setdefault(call["name"], call["args"])
        sources = [f["text"] for f in fragments]
        plans: list[ToolPlan | Exception] = []
        for tool in tools:
            route = self.routes.get(tool.name)
            if route is None:
                plans.append(ToolPlan(None, "у инструмента нет описания для LangChain (factory.ROUTES)"))
            elif tool.name not in calls:
                plans.append(ToolPlan(None, "модель не вызвала инструмент"))
            else:
                try:
                    plans.append(route.to_plan(calls[tool.name], query, sources))
                except Exception as e:  # как сбой plan в основном планировщике: статус error у этого инструмента
                    log.error("external_step_failed", tool=tool.name, exc_info=True)
                    plans.append(e)
        info = {"calls": [{"tool": c["name"], **loggable("args", json.dumps(c["args"], ensure_ascii=False),
                                                         self.log_payloads)} for c in reply.tool_calls]}  # fmt: skip
        return plans, info
