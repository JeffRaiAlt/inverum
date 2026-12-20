"""Исключения, общие для всех подпакетов."""

from __future__ import annotations

from typing import Literal


class RagError(Exception):
    """Базовая ошибка системы."""


class ConfigError(RagError):
    pass


class UnsupportedFormat(RagError):
    """Формат файла не поддерживается ни одним парсером."""


class NoTextLayer(RagError):
    """PDF без текстового слоя (скан); OCR появится в И3."""


class TriageQuarantine(RagError):
    """Карантин не пуст, а ``triage.fail_on_quarantine = true``: сборка ждёт ручных решений."""


class BuildNotFound(RagError):
    pass


class BuildIncomplete(RagError):
    pass


class IndexMismatch(RagError):
    """Индекс построен другой моделью или другим анализатором, чем указано в конфиге."""


# вид сбоя LLM: по нему пользователю подсказывается, что проверить
LLMErrorKind = Literal["connect", "timeout", "rate_limit", "server", "auth", "not_found", "bad_request"]
LLM_HINTS: dict[str, str] = {
    "connect": "сервер LLM не отвечает: запущен ли он и верен ли llm.base_url",
    "timeout": "модель не ответила за llm.timeouts.read_s: она загружается, перегружена или таймаут мал",
    "rate_limit": "провайдер перегружен или ограничил частоту запросов (429): повторите позже "
    "или увеличьте llm.retries и llm.retry_delay_s",
    "server": "ошибка на стороне сервера LLM (5xx): смотрите его журнал",
    "auth": "провайдер не принял ключ: проверьте переменную из llm.api_key_env (обычно LLM_API_KEY)",
    "not_found": "нет такой модели или адреса: проверьте llm.model и llm.base_url",
    "bad_request": "провайдер отклонил запрос (причина выше): проверьте llm.model — часть провайдеров отвечает "
    "так и на неизвестную модель — и параметры, которые сервер может не знать (llm.reasoning_effort)",
}


class LLMError(RagError):
    """Сбой обращения к LLM. ``kind`` — вид сбоя, по нему ``hint`` подсказывает, что проверить; текст исключения —
    причина от провайдера без ключа API."""

    default_kind: LLMErrorKind = "server"

    def __init__(self, message: str, kind: LLMErrorKind | None = None) -> None:
        super().__init__(message)
        self.kind: LLMErrorKind = kind or self.default_kind

    @property
    def hint(self) -> str:
        return LLM_HINTS[self.kind]


class LLMUnavailable(LLMError):
    """LLM-сервер недоступен после всех повторов (сеть, таймаут, 429, 5xx)."""

    default_kind = "connect"


class LLMBadRequest(LLMError):
    """LLM-сервер отклонил запрос (4xx кроме 429): повторять бессмысленно."""

    default_kind = "bad_request"
