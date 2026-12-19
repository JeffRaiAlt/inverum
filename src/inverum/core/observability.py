"""Наблюдаемость: технический лог (structlog) и логический трейс (artifacts_and_logging §6–7).

* Технический лог пишет каждый компонент через ``get_logger(__name__)``.
* Трейс пишут только оркестраторы (``Answerer``, сборка) через ``TraceRecorder``.
* Корреляционные поля (build_id, exp_id, trace_id, qid) передаются через contextvars.
* Цепочка вызовов — декоратор ``@traced``: на уровне DEBUG вход, аргументы, результат и время каждого
  значимого метода. ``call_id`` и ``parent`` связывают вызовы в дерево, в том числе через потоки.
"""

from __future__ import annotations

import contextvars
import dataclasses
import functools
import inspect
import json
import logging
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Mapping
from concurrent.futures import Executor, Future
from contextlib import contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol, TypeVar

import structlog
from pydantic import BaseModel

from inverum.core.config import LoggingConfig
from inverum.core.hashing import sha1_text

TRACE_SCHEMA = "1"
_SECRET_NAMES = {"authorization", "password", "secret", "token", "api_key", "apikey"}
_SECRET_SUFFIXES = ("_key", "_token", "_secret", "_password")


def _is_secret(name: str) -> bool:
    low = name.lower()
    return low in _SECRET_NAMES or low.endswith(_SECRET_SUFFIXES)


def _drop_secrets(_: Any, __: str, event: dict[str, Any]) -> dict[str, Any]:
    for name in list(event):
        if _is_secret(name):
            event[name] = "***"
    return event


_SHARED_PROCESSORS: list[Any] = [
    structlog.contextvars.merge_contextvars,
    structlog.stdlib.add_log_level,
    structlog.stdlib.add_logger_name,
    structlog.processors.TimeStamper(fmt="iso", utc=True, key="ts"),
    _drop_secrets,
]


class _ConsoleView:
    """Вид записи для человека: слева местное время ``yyyy-MM-dd HH:mm:ss.SSS``, ``build_id`` — только когда
    он сменился. В JSONL-файлах остаются ``ts`` в UTC и ``build_id`` в каждой записи: по ним ищет машина."""

    def __init__(self) -> None:
        self._build_id: Any = None

    def __call__(self, _: Any, __: str, event: dict[str, Any]) -> dict[str, Any]:
        event.pop("ts", None)
        if event.get("event") in _ARROWS and "fn" in event:  # цепочка вызовов: отступ по глубине
            depth = event.pop("depth", 0)
            event["event"] = f"{'  ' * depth}{_ARROWS[event['event']]} {event.pop('fn')}"
            event.pop("call_id", None)
            event.pop("parent", None)
        created = datetime.fromtimestamp(event["_record"].created)
        event["timestamp"] = created.isoformat(sep=" ", timespec="milliseconds")
        build_id = event.get("build_id")
        if build_id is not None:
            if build_id == self._build_id:
                del event["build_id"]
            self._build_id = build_id
        return event


def _json_formatter() -> logging.Formatter:
    return structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=_SHARED_PROCESSORS,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
    )


def setup_logging(cfg: LoggingConfig, log_file: Path | None = None) -> None:
    """Настраивает stdlib logging + structlog: консоль для человека, JSONL для машины."""
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    console_level = (cfg.console_level or cfg.level).upper()
    # корневой логгер пропускает самый подробный из уровней, а каждый вывод отсекает лишнее сам
    root.setLevel(min(logging.getLevelName(cfg.level.upper()), logging.getLevelName(console_level)))
    global _LOG_PAYLOADS, _FILE_LEVEL
    _LOG_PAYLOADS = cfg.log_payloads
    _FILE_LEVEL = cfg.level.upper()

    if cfg.console:
        console = logging.StreamHandler(sys.stderr)
        console.setLevel(console_level)
        console.setFormatter(
            structlog.stdlib.ProcessorFormatter(
                foreign_pre_chain=_SHARED_PROCESSORS,
                processors=[
                    _ConsoleView(),
                    structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                    structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty()),
                ],
            )
        )
        root.addHandler(console)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(_FILE_LEVEL)
        fh.setFormatter(_json_formatter())
        root.addHandler(fh)

    for noisy in (
        "httpx",
        "httpx2",
        "httpcore",
        "urllib3",
        "sentence_transformers",
        "filelock",
        "huggingface_hub",
        "transformers",
        "bm25s",
        # на DEBUG пишут о своей внутренней работе: цепочку вызовов inverum это только зашумляет
        "asyncio",
        "fsspec",
        "PIL",
        "matplotlib",
        "multipart",
        "python_multipart",
        "h11",
        "websockets",
        "gradio",
        "gradio_client",
        "markdown_it",
        "torch",
        "numba",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("uvicorn").setLevel(logging.INFO)  # адрес запущенного сервиса — INFO
    for name, level in cfg.levels.items():  # последними: явная настройка важнее умолчаний выше
        logging.getLogger(name).setLevel(level.upper())

    structlog.configure(
        processors=[*_SHARED_PROCESSORS, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


@contextmanager
def log_to_file(path: Path) -> Iterator[None]:
    """Дополнительно пишет технический лог в файл артефакта (build, эксперимент)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setLevel(_FILE_LEVEL)
    handler.setFormatter(_json_formatter())
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)


@contextmanager
def bind_context(**fields: Any) -> Iterator[None]:
    """Добавляет поля ко всем записям технического лога внутри блока ``with``, на любой глубине вызовов.

    Пример::

        with bind_context(trace_id=tid, qid=qid):
            planner.answerer.answer(...)  # где-то глубже: log.info("llm_call", ms=2539)
        # в записи llm_call будут trace_id и qid, хотя answer и LLM-клиент о них не знают

    Как работает:
    - поля кладутся в ``contextvars``. У каждого потока и каждой async-задачи свои значения,
      поэтому параллельные запросы сервиса не смешивают свои ``trace_id``;
    - процессор ``merge_contextvars`` (первый в ``_SHARED_PROCESSORS``) при каждой записи лога
      берёт из контекста все текущие поля и добавляет их к записи;
    - на выходе из блока восстанавливаются прежние значения. Блоки можно вкладывать:
      ``run_experiment`` задаёт ``exp_id`` и ``build_id``, внутри ``Planner.ask`` добавляет
      ``trace_id`` и ``qid``; после вопроса остаются только ``exp_id`` и ``build_id``;
    - поля со значением ``None`` пропускаются: в лог не попадёт ``qid=None``.

    Ограничения:
    - новый поток контекст не наследует. Задачи в ``ThreadPoolExecutor`` отправляйте через
      ``submit_with_context``, иначе их записи останутся без ``trace_id``;
    - поля попадают только в технический лог. В трейс (``TraceRecorder``) и в журнал аудита
      их пишут явно;
    - запись ``call`` от ``@traced`` у метода, который сам открывает ``bind_context`` (``Planner.ask``),
      делается до входа в блок, поэтому её поля ещё не содержат.

    Где задаётся: ``Planner.ask`` и ``search`` — ``trace_id``, ``qid``; ``Builder.build`` — ``build_id``;
    ``run_experiment`` — ``exp_id``, ``build_id``; ``contract_eval.retrieval`` — ``qid``.
    """
    with structlog.contextvars.bound_contextvars(**{k: v for k, v in fields.items() if v is not None}):
        yield


def submit_with_context(pool: Executor, fn: Callable[..., Any], *args: Any) -> Future[Any]:
    """ThreadPoolExecutor не переносит contextvars сам: без этого логи из потоков теряют trace_id."""
    ctx = contextvars.copy_context()
    return pool.submit(ctx.run, fn, *args)


# ---------- цепочка вызовов (DEBUG) ----------

_ARROWS = {"call": "→", "return": "←", "raise": "✗"}
_CALL: contextvars.ContextVar[tuple[str, int] | None] = contextvars.ContextVar("inverum_call", default=None)
_LOG_PAYLOADS = True  # setup_logging берёт из logging.log_payloads: тексты открыто или хэшем
_FILE_LEVEL = "NOTSET"  # уровень файлов JSONL (logging.level); NOTSET — всё, что пропустил корневой логгер
_MAX_TEXT = 300
_MAX_ITEMS = 5
_MAX_DEPTH = 2
_MAX_FIELDS = 12  # модель с большим числом полей (AppConfig) пишется именем типа

F = TypeVar("F", bound=Callable[..., Any])


def _text(value: str) -> str:
    if not _LOG_PAYLOADS:
        return f"sha1:{sha1_text(value)[:12]} len={len(value)}"
    return value if len(value) <= _MAX_TEXT else f"{value[:_MAX_TEXT]}…(+{len(value) - _MAX_TEXT})"


def brief(value: Any, depth: int = 0) -> Any:
    """Короткое представление значения для лога: фрагмент — его id и оценка, список — длина и начало,
    компонент (модель, клиент, индекс) — имя типа. Тексты — по ``log_payloads``, секреты — ``***``."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _text(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (Decimal, date, Path, uuid.UUID)):
        return str(value)
    kind = type(value).__name__
    if kind == "ScoredChunk":
        return f"{value.chunk.chunk_id}@{value.score:.4f}"
    if kind == "Chunk":
        return value.chunk_id
    if kind == "Document":
        return f"{value.doc_id} ({len(value.blocks)} блоков)"
    if hasattr(value, "shape") and hasattr(value, "dtype"):  # numpy
        return f"array{tuple(value.shape)}"
    if depth >= _MAX_DEPTH:
        return f"<{kind}>"
    if isinstance(value, Mapping):
        items = list(value.items())
        out = {str(k): "***" if _is_secret(str(k)) else brief(v, depth + 1) for k, v in items[:_MAX_FIELDS]}
        if len(items) > _MAX_FIELDS:
            out["…"] = f"ещё {len(items) - _MAX_FIELDS}"
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        seq = list(value)
        if len(seq) <= _MAX_ITEMS:
            return [brief(v, depth + 1) for v in seq]
        return {"n": len(seq), "head": [brief(v, depth + 1) for v in seq[:3]]}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        names = [f.name for f in dataclasses.fields(value)]
    elif isinstance(value, BaseModel):
        names = list(type(value).model_fields)
    else:
        return f"<{kind}>"  # компонент: его состояние в лог не идёт
    if len(names) > _MAX_FIELDS:
        return f"<{kind}>"
    return {"_type": kind, **{n: "***" if _is_secret(n) else brief(getattr(value, n), depth + 1) for n in names}}


def traced(fn: F | None = None, *, result: bool = True, skip: tuple[str, ...] = ()) -> Any:
    """DEBUG-лог вызова: ``call`` с аргументами, ``return`` с результатом и временем, ``raise`` при исключении.

    ``call_id`` и ``parent`` связывают вызовы в дерево; ``depth`` — глубина вложенности. Выше DEBUG декоратор
    ничего не делает, кроме одной проверки уровня. ``result=False`` — не писать результат (он большой
    или уже записан в лог самим методом). ``skip`` — аргументы, которые не пишутся: одинаковые во всех вызовах
    настройки, уже записанные при создании."""

    def wrap(f: F) -> F:
        name = f.__qualname__.replace(".<locals>", "")
        std = logging.getLogger(f.__module__)
        log = get_logger(f.__module__)
        sig = inspect.signature(f)

        @functools.wraps(f)
        def inner(*args: Any, **kwargs: Any) -> Any:
            if not std.isEnabledFor(logging.DEBUG):
                return f(*args, **kwargs)
            parent = _CALL.get()
            depth = parent[1] + 1 if parent else 0
            call_id = uuid.uuid4().hex[:8]
            try:
                bound = sig.bind_partial(*args, **kwargs).arguments
            except TypeError:
                bound = {}
            shown = {
                k: "***" if _is_secret(k) else brief(v) for k, v in bound.items() if k not in ("self", "cls", *skip)
            }
            ids = {"fn": name, "call_id": call_id, "parent": parent[0] if parent else None, "depth": depth}
            log.debug("call", **ids, args=shown)
            token = _CALL.set((call_id, depth))
            t0 = time.perf_counter()
            try:
                out = f(*args, **kwargs)
            except Exception as e:
                ms = round((time.perf_counter() - t0) * 1000, 1)
                log.debug("raise", **ids, ms=ms, error=f"{type(e).__name__}: {e}")
                raise
            finally:
                _CALL.reset(token)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            log.debug("return", **ids, ms=ms, **({"result": brief(out)} if result else {}))
            return out

        return inner  # type: ignore[return-value]

    return wrap(fn) if fn is not None else wrap


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# ---------- логический трейс ----------


class TraceSink(Protocol):
    def write(self, trace: dict[str, Any]) -> None: ...


class NullTraceSink:
    def write(self, trace: dict[str, Any]) -> None:
        pass


class MemoryTraceSink:
    def __init__(self) -> None:
        self.traces: list[dict[str, Any]] = []

    def write(self, trace: dict[str, Any]) -> None:
        self.traces.append(trace)


class JsonlTraceSink:
    """Одна строка JSON на трейс; запись потокобезопасна."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, trace: dict[str, Any]) -> None:
        line = json.dumps(trace, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def read_traces(path: Path, trace_id: str | None = None, last: int = 1, scan: int = 20000) -> list[dict[str, Any]]:
    """Трейсы из журнала, новые последними: по ``trace_id`` — один, иначе последние ``last``.
    Просматриваются только ``scan`` последних строк: журнал растёт без ограничений."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        tail = deque(f, maxlen=scan)
    if trace_id is None:
        return [json.loads(line) for line in list(tail)[-last:] if line.strip()]
    needle = f'"trace_id": "{trace_id}"'
    return next(([json.loads(line)] for line in reversed(tail) if needle in line), [])


class StageRecord:
    def __init__(self, name: str) -> None:
        self.data: dict[str, Any] = {"stage": name, "status": "ok"}

    def set(self, **fields: Any) -> None:
        self.data.update(fields)

    def skip(self, reason: str) -> None:
        self.data.update(status="skipped", reason=reason)


class TraceRecorder:
    """Собирает трейс запроса по стадиям. Пропущенная стадия тоже записывается, с причиной."""

    def __init__(self, sink: TraceSink, trace_id: str, **header: Any) -> None:
        self._sink = sink
        self._t0 = time.perf_counter()
        self.trace: dict[str, Any] = {
            "trace_schema": TRACE_SCHEMA,
            "trace_id": trace_id,
            "ts": utc_now(),
            **header,
            "stages": [],
        }

    @contextmanager
    def stage(self, name: str) -> Iterator[StageRecord]:
        record = StageRecord(name)
        t0 = time.perf_counter()
        try:
            yield record
        except Exception as e:
            record.set(status="error", error=f"{type(e).__name__}: {e}")
            raise
        finally:
            record.data["ms"] = int((time.perf_counter() - t0) * 1000)
            self.trace["stages"].append(record.data)

    def stage_ms(self) -> dict[str, int]:
        return {s["stage"]: s["ms"] for s in self.trace["stages"]}

    def finish(self, result: dict[str, Any]) -> int:
        total = int((time.perf_counter() - self._t0) * 1000)
        self.trace["result"] = result
        self.trace["timings_ms"] = {"total": total}
        self._sink.write(self.trace)
        return total
