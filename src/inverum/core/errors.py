"""Исключения, общие для всех подпакетов."""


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


class LLMUnavailable(RagError):
    """LLM-сервер недоступен после всех повторов (сеть, таймаут, 5xx)."""


class LLMBadRequest(RagError):
    """LLM-сервер отклонил запрос (4xx): повторять бессмысленно."""
