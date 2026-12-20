"""HTTP-сервис по единому контракту проверки (docs/contract.md).

Обязательные эндпоинты: ``GET /health``, ``POST /index``, ``POST /ask``.
Сверх контракта: ``POST /search``, ``GET /ready``, администрирование ``/admin/*`` и интерфейс ``/ui``.
Сервис стартует и без индекса (``index_ready: false``): индекс строится вызовом ``POST /index``.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from inverum import SLOGAN
from inverum.core.config import BUILD_SECTIONS, AppConfig, config_chain
from inverum.core.errors import LLM_HINTS, BuildNotFound, LLMError, RagError
from inverum.core.interfaces import Embedder, GenParams, LLMClient, Message, Reranker
from inverum.core.models import Mode
from inverum.core.observability import TraceSink, get_logger, read_traces, traced, utc_now
from inverum.experimental.highlight import Highlighter
from inverum.experimental.metadata_filter import FiltersDisabled, SearchFilter
from inverum.pipeline import admin, factory
from inverum.pipeline.answer_cache import AnswerCache, cache_key
from inverum.pipeline.artifacts import read_documents, read_json, write_json
from inverum.pipeline.build import Builder
from inverum.pipeline.contract import ask_view, doc_id_collisions, external_status, retrieved_view
from inverum.pipeline.runtime import Runtime, resolve_build

log = get_logger(__name__)
FOLDER_SCAN_LIMIT = 20_000  # сколько файлов просматривать при подсчёте документов в папке: корень диска — не минуты


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: Mode = "local_only"
    top_k: int = Field(default=5, ge=1, le=50)
    filters: SearchFilter | None = None  # ЭКСПЕРИМЕНТАЛЬНО §3, сверх контракта


class IndexRequest(BaseModel):
    data_dir: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int | None = Field(default=None, ge=1, le=50)
    filters: SearchFilter | None = None  # ЭКСПЕРИМЕНТАЛЬНО §3


class UTF8JSONResponse(JSONResponse):
    """Кодировка в заголовке явно: без неё Windows PowerShell 5.1 читает ответ как Latin-1 и портит кириллицу."""

    media_type = "application/json; charset=utf-8"


def _error(status_code: int, message: str, **extra: Any) -> JSONResponse:
    return UTF8JSONResponse(status_code=status_code, content={"status": "error", "error_message": message, **extra})


class ServiceState:
    """Текущий рантайм и всё, что переиспользуется между переиндексациями (модель эмбеддингов, LLM-клиент)."""

    def __init__(
        self,
        cfg: AppConfig,
        runtime: Runtime | None = None,
        embedder: Embedder | None = None,
        llm: LLMClient | None = None,
        trace_sink: TraceSink | None = None,
        reranker: Reranker | None = None,
        config_path: Path | None = None,
    ) -> None:
        self.start_cfg = cfg  # конфиг запуска: DATA_DIR из окружения — каталог по умолчанию для POST /index
        self.folder_root = Path(cfg.source.root).resolve() if cfg.serve.restrict_folders else None
        self.selection_path = cfg.paths.var / "selected-folder.json"
        self.base_cfg = cfg  # конфиг запуска с изменениями из /admin/config
        self.cfg = cfg  # конфиг текущего индекса (после /index с data_dir — другой каталог)
        self.overrides: dict[str, Any] = {}  # изменения настроек через /admin/config
        self.descriptions: dict[str, str] = {}  # подсказки формы: комментарии основного конфига, поверх — наследника
        for file in reversed(config_chain(config_path)) if config_path and config_path.exists() else []:
            self.descriptions.update({k: v for k, v in admin.toml_descriptions(file).items() if v})
        self.eval_job: dict[str, Any] = {"state": "idle"}  # одна оценка за раз: она занимает LLM и GPU
        self._eval_lock = threading.Lock()
        self.runtime = runtime
        self.embedder = embedder or (runtime.embedder if runtime else None)
        self.llm = llm or (runtime.llm if runtime else None)
        self.reranker = reranker or (
            runtime.reranker if runtime else None
        )  # 2 ГБ: грузится один раз, не на каждый /index
        self.trace_sink = trace_sink
        self.answers = AnswerCache(cfg.answer.cache_max_entries, cfg.answer.cache_external_ttl_s)  # кэш /ask
        self.lock = threading.Lock()  # переиндексации не идут параллельно; /ask работает со старым индексом до замены

    @classmethod
    def start(cls, cfg: AppConfig, config_path: Path | None = None) -> ServiceState:
        """Холодный старт: модель грузится сразу; индекс подхватывается, если build для текущих данных уже есть."""
        embedder = factory.make_embedder(cfg)
        llm = factory.make_llm(cfg)
        reranker = factory.make_reranker(cfg)
        state = cls(cfg, embedder=embedder, llm=llm, reranker=reranker, config_path=config_path)
        if state.folder_root is not None:
            # Первый запуск не должен хешировать все коллекции в подключённой папке.
            try:
                selected = read_json(state.selection_path)["folder"]
                cfg = state._with_root(selected)
            except (OSError, ValueError, KeyError, TypeError):
                return state
            state.cfg = cfg
        try:
            state.runtime = Runtime(cfg, resolve_build(cfg, None), llm=llm, embedder=embedder, reranker=reranker)
        except (BuildNotFound, FileNotFoundError) as e:
            log.info("index_not_ready", reason=str(e))
        return state

    def _with_root(self, data_dir: str | None) -> AppConfig:
        """Конфиг для папки документов из запроса; пусто — папка запуска (DATA_DIR)."""
        cfg = self.base_cfg
        path = Path(data_dir).expanduser() if data_dir else Path(cfg.source.root)
        if self.folder_root is not None:
            path = (self.folder_root / path).resolve()
            if not path.is_relative_to(self.folder_root):
                raise FileNotFoundError(f"Выберите папку внутри {self.folder_root}")
        if not path.is_dir():
            raise FileNotFoundError(f"каталог с документами не найден: {path}")
        return cfg.model_copy(update={"source": cfg.source.model_copy(update={"root": path})})

    @traced
    def reindex(self, data_dir: str | None) -> dict[str, Any]:
        cfg = self._with_root(data_dir)
        with self.lock:
            t0 = time.perf_counter()
            if self.embedder is None:
                self.embedder = factory.make_embedder(cfg)
            result = Builder(cfg, embedder=self.embedder).build()
            runtime = Runtime(cfg, result.paths, llm=self.llm, embedder=self.embedder, reranker=self.reranker,
                              trace_sink=self.trace_sink)  # fmt: skip
            if self.folder_root is not None:
                relative = Path(cfg.source.root).relative_to(self.folder_root)
                write_json(self.selection_path, {"folder": relative.as_posix()})
            self.cfg, self.runtime = cfg, runtime
            self.answers.clear()  # ответы старого индекса больше не найдутся по ключу: освобождаем память
            elapsed = time.perf_counter() - t0
        collisions = doc_id_collisions(read_documents(result.paths))
        log.info("reindexed", build_id=result.build_id, status=result.status, documents=runtime.documents)
        return {
            "status": "ok",
            "documents_indexed": runtime.documents,
            "chunks_indexed": len(runtime.chunks),
            "elapsed_sec": round(elapsed, 2),
            "build_id": result.build_id,
            "cached": result.status == "exists",  # те же документы и настройки — готовый build, без пересчёта
            "warnings": [f"одинаковый doc_id {k}: {', '.join(v)}" for k, v in collisions.items()],
        }

    # ---------- администрирование (/admin) ----------

    @traced
    def configure(self, values: dict[str, Any] | None) -> None:
        """Новые значения настроек; ``None`` — вернуть конфиг запуска. Настройки запроса применяются сразу."""
        overrides = {**self.overrides, **values} if values is not None else {}
        base = admin.set_option(self.start_cfg, overrides)
        cfg = admin.set_option(self.cfg, overrides)  # ошибка значения — до любых изменений
        with self.lock:
            old = self.cfg
            self.overrides, self.base_cfg, self.cfg = overrides, base, cfg
            if cfg.embedding != old.embedding:
                self.embedder = None  # новая модель загрузится при POST /index; текущий индекс работает со своей
            if cfg.llm != old.llm:
                self.llm = factory.make_llm(cfg)
            if cfg.answer != old.answer:  # другие настройки ответа — старые ответы не нужны
                self.answers = AnswerCache(cfg.answer.cache_max_entries, cfg.answer.cache_external_ttl_s)
            if cfg.rerank.model_dump(exclude={"min_score", "candidates"}) != old.rerank.model_dump(
                exclude={"min_score", "candidates"}
            ):
                self.reranker = factory.make_reranker(cfg)  # 2 ГБ: только если сменилась сама модель
            if self.runtime is not None:  # настройки сборки ждут POST /index: индекс построен по старым
                built = self.runtime.cfg
                runtime_cfg = cfg.model_copy(update={s: getattr(built, s) for s in ("source", *BUILD_SECTIONS)})
                self.runtime = Runtime(runtime_cfg, self.runtime.paths, llm=self.llm, embedder=self.runtime.embedder,
                                       reranker=self.reranker, trace_sink=self.trace_sink)  # fmt: skip
        log.info("config_changed", keys=sorted(values or {}), reset=values is None)

    def config_view(self) -> dict[str, Any]:
        built = self.runtime.cfg if self.runtime else self.cfg
        return {
            "fields": admin.config_fields(self.cfg, self.descriptions),
            "changes": [admin.as_set_option(k, v) for k, v in self.overrides.items()],
            "reindex_needed": any(getattr(built, s) != getattr(self.cfg, s) for s in BUILD_SECTIONS),
        }

    def folder_view(self, path: str | None, count_documents: bool = True) -> dict[str, Any]:
        start = Path(self._with_root(path or str(self.cfg.source.root)).source.root)

        def count(folder: Path) -> tuple[int, bool]:
            cfg = self.base_cfg.model_copy(update={"source": self.base_cfg.source.model_copy(update={"root": folder})})
            return factory.make_connector(cfg).count(FOLDER_SCAN_LIMIT)

        return admin.folder_view(start, count if count_documents else None, root=self.folder_root)

    @traced
    def triage(self, data_dir: str | None) -> dict[str, Any]:
        """Отбор без индексации; файлы групп не копируются: в интерфейсе нужен только итог."""
        from inverum.pipeline.selection import run_triage
        from inverum.triage.report import STATUS_RU

        cfg = self._with_root(data_dir)
        t0 = time.perf_counter()
        result = run_triage(cfg, copy_files=False)
        return {
            "triage_id": result.triage_id,
            "data_dir": str(cfg.source.root),
            "report_dir": str(result.root),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "counts": result.selection.counts(),
            "summary": (result.root / "summary.md").read_text(encoding="utf-8"),
            "groups": read_json(result.root / "groups.json"),
            "status_titles": STATUS_RU,  # статусы файлов по-русски, как в summary.md
        }

    def index_view(self) -> dict[str, Any]:
        from inverum.pipeline.ingest_summary import format_summary

        rt = self.runtime
        if rt is None:
            return {"index_ready": False, "data_dir": str(self.cfg.source.root)}
        report = rt.paths.root / "ingest_report.json"
        summary = read_json(report).get("summary") if report.exists() else None
        return {
            "index_ready": True,
            "data_dir": str(rt.cfg.source.root),
            "build_id": rt.build_id,
            "documents": rt.documents,
            "chunks": len(rt.chunks),
            "summary": format_summary(summary) if summary else None,
        }

    @traced
    def start_eval(
        self, answers: bool, label: str | None, self_check: bool = True, retrieval: bool = True
    ) -> dict[str, Any]:
        """Оценка в фоне; ход и итог — в ``eval_job`` (GET /admin/eval). Вторая оценка, пока идёт первая, — EvalBusy."""
        with self._eval_lock:
            if self.eval_job["state"] == "running":
                raise admin.EvalBusy("оценка уже идёт")
            if not (self_check or retrieval or answers):
                raise ValueError("не выбран ни один этап оценки")
            rt = self._eval_runtime()
            job: dict[str, Any] = {"state": "running", "stage": "подготовка", "done": 0, "total": 0,
                                   "label": label, "answers": answers, "started": utc_now()}  # fmt: skip
            self.eval_job = job

        def progress(stage: str, done: int, total: int) -> None:
            job.update(stage=stage, done=done, total=total)

        def work() -> None:
            try:
                job.update(result=self.evaluate(answers, label, progress, rt, self_check, retrieval), state="done")
            except Exception as e:  # ошибка оценки — в статус задачи, сервис продолжает работать
                log.exception("eval_failed")
                job.update(state="error", error=f"{type(e).__name__}: {e}")
            job["finished"] = utc_now()

        threading.Thread(target=work, name="eval", daemon=True).start()
        return dict(job)

    @traced
    def check_llm(self) -> dict[str, Any]:
        """Проверка подключения к LLM настоящим коротким запросом: /models отвечает и тогда, когда модель
        не скачана или ключ не даёт права на генерацию. Сбой — вид, причина без ключа API и что проверить."""
        llm, cfg = self.llm, self.cfg.llm
        head = {"model": cfg.model, "base_url": cfg.base_url}
        if llm is None:
            return {**head, "ok": False, "kind": "connect", "reason": "LLM не настроена", "hint": LLM_HINTS["connect"]}
        messages = [Message("system", "Ответь одним словом: ok."), Message("user", "Проверка связи.")]
        try:
            result = llm.complete(messages, GenParams(max_tokens=16, json_mode=False))
        except LLMError as e:
            return {**head, "ok": False, "kind": e.kind, "reason": str(e), "hint": e.hint}
        return {
            **head,
            "ok": True,
            "answered_by": result.model,
            "ms": result.latency_ms,
            "reply": result.text[:80],
            "finish_reason": result.finish_reason,
        }  # length при пустом ответе — токены ушли на рассуждение

    def _eval_runtime(self) -> Runtime:
        rt = self.runtime
        if rt is None:
            raise ValueError("индекс не построен: вызовите POST /index")
        if self.cfg.eval.questions is None or not self.cfg.eval.questions.exists():
            raise ValueError(f"файл вопросов не найден: {self.cfg.eval.questions} (настройка eval.questions)")
        return rt

    @traced
    def evaluate(
        self,
        answers: bool,
        label: str | None,
        on_progress: Callable[[str, int, int], None] | None = None,
        rt: Runtime | None = None,
        self_check: bool = True,
        retrieval: bool = True,
    ) -> dict[str, Any]:
        """Оценка на вопросах eval.questions текущим индексом и текущими настройками."""
        from inverum.pipeline.experiment import run_experiment

        rt = rt or self._eval_runtime()
        result = run_experiment(rt.cfg, rt.paths, label=label, with_answers=answers, on_progress=on_progress,
                                with_self_check=self_check, with_retrieval=retrieval,
                                llm=self.llm, embedder=rt.embedder, reranker=self.reranker)  # fmt: skip
        metrics = result.metrics
        return {
            "exp_id": result.exp_id,
            "report_url": f"/admin/report/{result.exp_id}",
            "retrieval": metrics.get("retrieval_docs", {}).get("by_retriever", {}),
            "answers": metrics.get("contract_answers"),
            "answers_skipped": metrics.get("answers_skipped"),
        }

    def find_trace(self, trace_id: str) -> dict[str, Any] | None:
        """Трейс запроса к сервису; ищется с конца журнала, среди последних записей."""
        found = read_traces(self.cfg.traces_path(), trace_id)
        return found[0] if found else None


def create_app(state: ServiceState) -> FastAPI:
    app = FastAPI(
        default_response_class=UTF8JSONResponse,
        title="inverum",
        version="0.1.0",
        description=SLOGAN,
    )

    @app.middleware("http")
    async def access_log(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        t0 = time.perf_counter()
        response = await call_next(request)
        if request.url.path.startswith("/ui"):  # файлы и служебные вызовы интерфейса — не в лог
            return response
        log.info(
            "http_access",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            ms=int((time.perf_counter() - t0) * 1000),
        )
        return response

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.error("http_unhandled", path=request.url.path, exc_info=exc)
        return _error(500, f"{type(exc).__name__}: {exc}")

    @app.get("/health")
    def health() -> dict[str, Any]:
        rt = state.runtime
        return {
            "status": "ok",
            "index_ready": rt is not None,
            "documents_indexed": rt.documents if rt else 0,
            "external_enabled": state.cfg.external.enabled,
            "chunks_indexed": len(rt.chunks) if rt else 0,
            "build_id": rt.build_id if rt else None,
        }

    @app.post("/index", response_model=None)
    def index(req: IndexRequest | None = None) -> dict[str, Any] | JSONResponse:
        """Полная переиндексация папки с документами (синхронно). Без data_dir — DATA_DIR из окружения."""
        try:
            return state.reindex(req.data_dir if req else None)
        except FileNotFoundError as e:
            return _error(400, str(e))
        except RagError as e:
            return _error(500, str(e))

    @app.post("/ask", response_model=None)
    def ask(req: AskRequest) -> dict[str, Any] | JSONResponse:
        rt = state.runtime
        if rt is None:
            return _error(
                503,
                "индекс не построен: вызовите POST /index",
                answer="",
                sources=[],
                retrieved=[],
                external_source=external_status(state.cfg, req.mode),
            )
        try:
            if req.filters is not None:  # ЭКСПЕРИМЕНТАЛЬНО §3
                rt = rt.filtered(req.filters)
        except FiltersDisabled as e:
            return _error(
                400,
                str(e),
                answer="",
                sources=[],
                retrieved=[],
                external_source=external_status(state.cfg, req.mode),
            )
        t0 = time.perf_counter()
        # кэш: тот же вопрос, индекс и настройки; с фильтрами (ЭКСПЕРИМЕНТАЛЬНО §3) — мимо кэша
        cfg = state.cfg
        key = None
        if cfg.answer.cache and req.filters is None:
            key = cache_key(req.question, req.mode, req.top_k, rt.paths.root.name, cfg)
            if (cached := state.answers.get(key)) is not None:
                cached["detail"]["cached"] = True  # trace_id — исходного ответа: его трейс и есть разбор
                cached["latency_ms"] = int((time.perf_counter() - t0) * 1000)
                return cached
        view = ask_view(rt.planner.ask(req.question, k=req.top_k, mode=req.mode), cfg, req.mode)
        view["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        if key is not None:
            state.answers.put(key, view)
        view["detail"]["cached"] = False
        return view

    @app.post("/search", response_model=None)
    def search(req: SearchRequest) -> dict[str, Any] | JSONResponse:
        """Сверх контракта: только поиск, без LLM. С ``retrieval.highlight`` у фрагментов есть ``highlights`` —
        отрезки ``[start, end)`` в ``excerpt`` (в символах), где совпали слова, числа и даты запроса."""
        rt = state.runtime
        if rt is None:
            return _error(503, "индекс не построен: вызовите POST /index")
        try:
            if req.filters is not None:  # ЭКСПЕРИМЕНТАЛЬНО §3
                rt = rt.filtered(req.filters)
        except FiltersDisabled as e:
            return _error(400, str(e))
        result = rt.planner.search(req.query, req.k)
        retrieved = retrieved_view(result.hits)
        if state.cfg.retrieval.highlight:  # ЭКСПЕРИМЕНТАЛЬНО §4
            highlighter = Highlighter(rt.analyzer, req.query)
            for item, hit in zip(retrieved, result.hits, strict=True):
                item["highlights"] = [list(span) for span in highlighter.spans(hit.chunk.text)]
        return {"trace_id": result.trace_id, "retrieved": retrieved}

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        """Сверх контракта: готовность индекса и доступность LLM (LLM на готовность не влияет)."""
        rt = state.runtime
        return {
            "ready": rt is not None,
            "build_id": rt.build_id if rt else None,
            "llm": {"model": state.cfg.llm.model, "available": state.llm.health() if state.llm else False},
        }

    app.include_router(admin.create_router(state))
    if state.cfg.serve.ui:
        _mount_ui(app, state)
    return app


def _mount_ui(app: FastAPI, state: ServiceState) -> None:
    """Интерфейс /ui — клиент этого же HTTP API. Без группы зависимостей ui сервис работает без него."""
    try:
        from inverum.ui import mount
    except ImportError:
        log.warning("ui_unavailable", hint="uv sync --extra ui")
        return
    mount(app, f"http://127.0.0.1:{state.cfg.serve.port}", admin.config_fields(state.cfg, state.descriptions))
