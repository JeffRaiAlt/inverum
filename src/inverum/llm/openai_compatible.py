"""Клиент OpenAI-совместимого API (vLLM, Ollama, llama.cpp, корпоративный шлюз) на httpx.

Надёжность MVP (stage2 §4.1): раздельные таймауты, повторы с экспоненциальной задержкой
только на сетевых ошибках, таймаутах, 429 и 5xx; на остальных 4xx не повторяем.
Circuit breaker и ограничение параллелизма — И4.
"""

from __future__ import annotations

import os
import time
from typing import Any, Sequence

import httpx
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from inverum.core.errors import ConfigError, LLMBadRequest, LLMUnavailable
from inverum.core.interfaces import GenParams, LLMResult, Message
from inverum.core.observability import get_logger, traced

log = get_logger(__name__)


class _Retryable(Exception):
    pass


def _is_retryable(e: BaseException) -> bool:
    return isinstance(e, (_Retryable, httpx.TransportError))


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        connect_timeout_s: float = 5,
        read_timeout_s: float = 60,
        retries: int = 2,
        reasoning_effort: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.retries = retries
        self.reasoning_effort = reasoning_effort
        headers = {}
        api_key = os.environ.get(api_key_env) if api_key_env else None
        if api_key:
            if not api_key.isascii():  # заголовок HTTP — только ASCII; сам ключ в сообщение не попадает
                raise ConfigError(f"{api_key_env} содержит не-ASCII символы: похоже, вместо ключа осталась заглушка")
            headers["Authorization"] = f"Bearer {api_key.strip()}"
        self._http = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(read_timeout_s, connect=connect_timeout_s),
            transport=transport,
        )

    @traced
    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._http.post("/chat/completions", json=payload)
        if response.status_code == 429 or response.status_code >= 500:
            raise _Retryable(f"HTTP {response.status_code}")
        if response.status_code >= 400:
            raise LLMBadRequest(f"HTTP {response.status_code}: {response.text[:300]}")
        return response.json()

    @traced
    def complete(self, messages: Sequence[Message], params: GenParams) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": params.temperature,
            "max_tokens": params.max_tokens,
        }
        if params.seed is not None:
            payload["seed"] = params.seed
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if params.json_schema is not None:
            schema = {"name": "answer", "strict": True, "schema": dict(params.json_schema)}
            payload["response_format"] = {"type": "json_schema", "json_schema": schema}
        elif params.json_mode:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        retrying = Retrying(
            stop=stop_after_attempt(self.retries + 1),
            wait=wait_exponential_jitter(multiplier=0.5, max=8),
            retry=retry_if_exception(_is_retryable),
            before_sleep=lambda rs: log.warning(
                "http_retry", attempt=rs.attempt_number, reason=str(rs.outcome.exception() if rs.outcome else "")
            ),
            reraise=True,
        )
        try:
            try:
                data = retrying(self._post, payload)
            except LLMBadRequest:
                if params.json_schema is None:
                    raise
                # сервер не знает json_schema: просим просто JSON, схему проверит вызывающий
                log.warning("json_schema_unsupported", model=self.model)
                data = retrying(self._post, {**payload, "response_format": {"type": "json_object"}})
        except (_Retryable, httpx.TransportError) as e:
            log.error("llm_unavailable", model=self.model, reason=f"{type(e).__name__}: {e}")
            raise LLMUnavailable(f"{type(e).__name__}: {e}") from e

        latency_ms = int((time.perf_counter() - t0) * 1000)
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        result = LLMResult(
            text=choice["message"].get("content") or "",
            model=data.get("model", self.model),
            latency_ms=latency_ms,
            finish_reason=choice.get("finish_reason"),
            usage={k: int(v) for k, v in usage.items() if isinstance(v, int)},
        )
        log.info(
            "llm_call",
            model=result.model,
            ms=latency_ms,
            finish_reason=result.finish_reason,
            tokens_in=result.usage.get("prompt_tokens"),
            tokens_out=result.usage.get("completion_tokens"),
        )
        return result

    @traced
    def health(self) -> bool:
        try:
            return self._http.get("/models", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False
