"""Кэш ответов POST /ask: тот же вопрос с тем же индексом и настройками — готовый ответ без поиска и LLM.

Ключ — нормализованный вопрос (регистр, пробелы, «ё»), режим, top_k, build_id и настройки, влияющие на ответ
(``RUNTIME_SECTIONS``). После переиндексации или правки настроек ключ другой, и старые ответы не находятся.
Не кэшируются сбои: LLM недоступна, внешний источник не ответил — иначе сбой закрепился бы после восстановления.
Ответ с данными внешних источников живёт ``answer.cache_external_ttl_s``: Википедия меняется.
Хранится в памяти сервиса, после перезапуска пуст. Оценка (eval) идёт мимо: она вызывает конвейер напрямую.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from inverum.core.config import RUNTIME_SECTIONS, AppConfig

# статусы инструментов, при которых ответ не кэшируется: источник не ответил
FAILED_TOOL = {"unavailable", "timeout", "error"}


def normalize(question: str) -> str:
    return " ".join(question.lower().replace("ё", "е").split())


def cache_key(question: str, mode: str, top_k: int, build_id: str, cfg: AppConfig) -> str:
    settings = {s: getattr(cfg, s).model_dump(mode="json") for s in RUNTIME_SECTIONS}
    raw = json.dumps([normalize(question), mode, top_k, build_id, settings], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def cacheable(view: dict[str, Any]) -> bool:
    """Ответ можно отдавать повторно: не сбой LLM и ни один внешний инструмент не упал."""
    if view.get("status") not in ("answered", "insufficient_evidence"):
        return False
    tools = (view.get("external_source") or {}).get("tools") or []
    return not any(t.get("status") in FAILED_TOOL for t in tools)


class AnswerCache:
    """LRU-кэш готовых ответов /ask. Потокобезопасный: обработчики FastAPI работают в пуле потоков."""

    def __init__(self, max_entries: int, external_ttl_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_entries = max_entries
        self.external_ttl_s = external_ttl_s
        self._clock = clock
        self._items: OrderedDict[str, tuple[dict[str, Any], float | None]] = OrderedDict()  # ответ, когда истекает
        self._lock = threading.Lock()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            view, expires = item
            if expires is not None and self._clock() >= expires:
                del self._items[key]
                return None
            self._items.move_to_end(key)
            return copy.deepcopy(view)

    def put(self, key: str, view: dict[str, Any]) -> bool:
        """Сохранить ответ, если его можно отдавать повторно; ``True`` — сохранён."""
        if not cacheable(view):
            return False
        external = bool((view.get("external_source") or {}).get("used"))
        expires = self._clock() + self.external_ttl_s if external else None
        with self._lock:
            self._items[key] = (copy.deepcopy(view), expires)
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)
        return True

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        return len(self._items)
