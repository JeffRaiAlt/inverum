"""Поддельный LLM-клиент для тестов: отдаёт заранее заданные ответы или бросает ошибки."""

from __future__ import annotations

from typing import Callable, Sequence

from inverum.core.interfaces import GenParams, LLMResult, Message

Reply = str | Exception | Callable[[Sequence[Message]], str]


class FakeLLMClient:
    def __init__(self, replies: Sequence[Reply], healthy: bool = True) -> None:
        self.model = "fake"
        self._replies = list(replies)
        self._healthy = healthy
        self.calls: list[list[Message]] = []

    def complete(self, messages: Sequence[Message], params: GenParams) -> LLMResult:
        self.calls.append(list(messages))
        reply = self._replies[min(len(self.calls), len(self._replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        text = reply(messages) if callable(reply) else reply
        return LLMResult(text=text, model=self.model, latency_ms=0, finish_reason="stop")

    def health(self) -> bool:
        return self._healthy
