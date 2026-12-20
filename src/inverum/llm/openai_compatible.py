"""Клиент OpenAI-совместимого API (vLLM, Ollama, llama.cpp, корпоративный шлюз) на httpx.

Надёжность MVP (stage2 §4.1): раздельные таймауты, повторы с экспоненциальной задержкой
только на сетевых ошибках, таймаутах, 429 и 5xx; на остальных 4xx не повторяем.
Пауза перед повтором i — ``retry_delay_s × 2^(i-1)``, не больше ``retry_max_delay_s``; при 429 с ``Retry-After`` —
сколько просит провайдер, но не больше потолка.

Сбой — ``LLMUnavailable`` или ``LLMBadRequest`` с видом сбоя (``kind``) и причиной от провайдера, из которой вырезан
ключ API: причину видит пользователь в чате. Circuit breaker и ограничение параллелизма — И4.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from typing import Any, Sequence

import httpx
from tenacity import RetryCallState, Retrying, retry_if_exception, stop_after_attempt

from inverum.core.errors import ConfigError, LLMBadRequest, LLMErrorKind, LLMUnavailable
from inverum.core.interfaces import GenParams, LLMResult, Message
from inverum.core.observability import get_logger, traced

log = get_logger(__name__)


MAX_REASON = 300  # сколько символов ответа провайдера показывать в причине
_BEARER = re.compile(r"(Bearer\s+)\S+", re.IGNORECASE)


class _Retryable(Exception):
    """Ответ, после которого стоит повторить: 429 или 5xx. ``retry_after`` — пауза, о которой просит провайдер."""

    def __init__(self, message: str, kind: LLMErrorKind, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after


def _is_retryable(e: BaseException) -> bool:
    return isinstance(e, (_Retryable, httpx.TransportError))


def _kind_of(e: BaseException) -> LLMErrorKind:
    """Вид сбоя после всех повторов. Не удалось соединиться (в т.ч. таймаут соединения) — connect."""
    if isinstance(e, _Retryable):
        return e.kind
    if isinstance(e, httpx.TimeoutException) and not isinstance(e, httpx.ConnectTimeout):
        return "timeout"
    return "connect"


def _status_kind(status: int) -> LLMErrorKind:
    return {401: "auth", 403: "auth", 404: "not_found"}.get(status, "bad_request")


def retry_after(response: httpx.Response) -> float | None:
    """Заголовок Retry-After: число секунд или дата HTTP. Нет или не разобрать — None."""
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError):
        return None


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        connect_timeout_s: float = 5,
        read_timeout_s: float = 60,
        retries: int = 2,
        retry_delay_s: float = 0.5,
        retry_max_delay_s: float = 8,
        reasoning_effort: str | None = None,
        thinking: str | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,  # тесты подменяют, чтобы не ждать паузы
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.retries = retries
        self.retry_delay_s = retry_delay_s
        self.retry_max_delay_s = retry_max_delay_s
        self.reasoning_effort = reasoning_effort
        self.thinking = thinking
        self._sleep = sleep
        headers = {}
        api_key = os.environ.get(api_key_env) if api_key_env else None
        self._secret = api_key.strip() if api_key else None  # вырезается из причин сбоя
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

    def _clean(self, text: str) -> str:
        """Причина для пользователя: без ключа API и заголовка Authorization, не длиннее MAX_REASON."""
        text = _BEARER.sub(r"\1***", text)
        if self._secret:
            text = text.replace(self._secret, "***")
        text = " ".join(text.split())
        return text if len(text) <= MAX_REASON else text[:MAX_REASON] + "…"

    def _reason(self, response: httpx.Response) -> str:
        body = self._clean(response.text)
        return f"HTTP {response.status_code}" + (f": {body}" if body else "")

    def _pause(self, state: RetryCallState) -> float:
        """Пауза перед повтором: по Retry-After, если провайдер его прислал, иначе экспоненциальная."""
        e = state.outcome.exception() if state.outcome else None
        if isinstance(e, _Retryable) and e.retry_after is not None:
            return min(e.retry_after, self.retry_max_delay_s)
        return min(self.retry_delay_s * 2 ** (state.attempt_number - 1), self.retry_max_delay_s)

    @traced
    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._http.post("/chat/completions", json=payload)
        if response.status_code == 429:
            raise _Retryable(self._reason(response), "rate_limit", retry_after(response))
        if response.status_code >= 500:
            raise _Retryable(self._reason(response), "server")
        if response.status_code >= 400:
            raise LLMBadRequest(self._reason(response), _status_kind(response.status_code))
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
        if self.thinking is not None:  # GLM (z.ai), DeepSeek: reasoning_effort они не учитывают
            payload["thinking"] = {"type": self.thinking}
        if params.json_schema is not None:
            schema = {"name": "answer", "strict": True, "schema": dict(params.json_schema)}
            payload["response_format"] = {"type": "json_schema", "json_schema": schema}
        elif params.json_mode:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        retrying = Retrying(
            stop=stop_after_attempt(self.retries + 1),
            wait=self._pause,
            sleep=self._sleep,
            retry=retry_if_exception(_is_retryable),
            before_sleep=lambda rs: log.warning(
                "http_retry",
                attempt=rs.attempt_number,
                pause_s=round(rs.upcoming_sleep, 2),
                reason=self._clean(str(rs.outcome.exception() if rs.outcome else "")),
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
            reason = str(e) if isinstance(e, _Retryable) else self._clean(f"{type(e).__name__}: {e}")
            log.error("llm_unavailable", model=self.model, kind=_kind_of(e), reason=reason)
            raise LLMUnavailable(reason, _kind_of(e)) from e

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
