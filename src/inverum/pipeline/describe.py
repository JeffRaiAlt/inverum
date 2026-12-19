"""Какие компоненты подключены: короткая сводка для консоли при запуске команд.

Только состав системы (какой коннектор, парсеры, ретриверы, модель, LLM, промпт, build) — без параметров
вроде k, порогов и таймаутов. Цель — сразу видеть, что запущено не с тем конфигом или не с тем build.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from inverum.answer.validators import VALIDATORS
from inverum.core.config import AppConfig
from inverum.pipeline.artifacts import BuildPaths, read_json

Scope = Literal["build", "triage", "search", "ask", "eval", "serve"]


def _embedder(cfg: AppConfig) -> str:
    if cfg.embedding.type == "hash":
        return "hash (тестовый)"
    revision = f"@{cfg.embedding.revision[:8]}" if cfg.embedding.revision else ""
    return f"{cfg.embedding.type} · {cfg.embedding.model}{revision}"


def _reranker(cfg: AppConfig) -> str:
    revision = f"@{cfg.rerank.revision[:8]}" if cfg.rerank.revision else ""
    gate = "порог отказа вкл." if cfg.rerank.min_score > 0 else "порог отказа выкл."
    return f"{cfg.rerank.type} · {cfg.rerank.model}{revision} · {gate}"


def _experimental(cfg: AppConfig, scope: Scope) -> list[str]:
    """Включённые ЭКСПЕРИМЕНТАЛЬНЫЕ режимы: по умолчанию список пуст. Режимы запроса при сборке не показываются."""
    build = [
        (cfg.index.analyzer.canonical, "даты и числа в BM25"),
    ]
    request = [
        (cfg.retrieval.max_per_doc > 0, f"не больше {cfg.retrieval.max_per_doc} на документ"),
        (cfg.retrieval.filters, "фильтры"),
        (cfg.retrieval.highlight, "подсветка"),
        (cfg.answer.mode == "auto", f"auto ≥ {cfg.answer.auto_min_score}"),
    ]
    return [name for on, name in (build if scope == "build" else build + request) if on]


def _triage(cfg: AppConfig) -> str:
    if not cfg.triage.enabled:
        return "выключен"

    def name(path: Path | None, missing: str) -> str:
        return str(path) if path is not None and path.exists() else missing

    rules = name(cfg.triage.rules, "по умолчанию")
    decisions = name(cfg.triage.decisions, "нет")
    return f"правила {rules} · решения {decisions}"


def _build(paths: BuildPaths, explicit: bool) -> str:
    manifest = read_json(paths.manifest)
    corpus = manifest.get("corpus", {})
    created = str(manifest.get("created_at", ""))[:16].replace("T", " ")
    how = "указан явно (--build)" if explicit else "соответствует конфигу"
    root = manifest.get("dataset", {}).get("root", "?")
    docs, chunks = corpus.get("documents", "?"), corpus.get("chunks", "?")
    return f"{paths.build_id} от {created} UTC · {root} · {docs} док., {chunks} фрагм. · {how}"


def describe(
    cfg: AppConfig,
    scope: Scope,
    config_path: Path | None = None,
    overrides: list[str] | None = None,
    build: BuildPaths | None = None,
    build_explicit: bool = False,
    retriever: str = "auto",
    env_keys: list[str] | None = None,
) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    if config_path is not None:
        extra = f" + окружение: {', '.join(env_keys)}" if env_keys else ""
        extra += f" + --set: {', '.join(o.split('=', 1)[0] for o in overrides)}" if overrides else ""
        chain = " ← ".join(cfg.files[1:])  # родители наследника: fast-eval.toml ← inverum.toml
        rows.append(("конфиг", f"{config_path}{' ← ' + chain if chain else ''}{extra}"))
    if scope in ("build", "triage"):
        rows.append(("источник", f"{cfg.source.type} · {cfg.source.root}"))
        rows.append(("отбор", _triage(cfg)))
        rows.append(("парсеры", f"docx · pdf:{cfg.ingest.pdf.engine}"))
    if scope == "build":
        rows.append(("чанкер", cfg.chunking.strategy))
        rows.append(("эмбеддинги", _embedder(cfg)))
        rows.append(("индексы", f"bm25 ({cfg.index.analyzer.stemmer}) · векторы numpy"))
    if build is not None:
        rows.append(("build", _build(build, build_explicit)))
    if scope in ("search", "ask", "eval", "serve"):
        if retriever in ("auto", "hybrid", "rerank"):
            rows.append(("поиск", "hybrid/rrf: " + " + ".join(cfg.retrieval.retrievers)))
        else:
            rows.append(("поиск", f"{retriever} (только он, --retriever)"))
        if (retriever == "auto" and cfg.rerank.enabled) or retriever == "rerank":
            rows.append(("reranker", _reranker(cfg)))
        if retriever != "bm25":
            rows.append(("эмбеддинги", _embedder(cfg)))
    if scope in ("ask", "eval", "serve"):
        host = urlparse(cfg.llm.base_url).netloc or cfg.llm.base_url
        rows.append(("LLM", f"{cfg.llm.type} · {cfg.llm.model} @ {host}"))
        rows.append(("промпт", f"{cfg.answer.prompt.as_posix()} · проверки: {', '.join(VALIDATORS)}"))
        if cfg.external.enabled:
            tools = ", ".join(cfg.external.tools)
            decide = f"решает {cfg.external.orchestrator}"  # кто выбирает инструменты: модель (langchain) или правила
            rows.append(
                (
                    "внешние",
                    f"{tools} · {decide} · промпт {cfg.external.prompt.as_posix()} · только local_plus_external",
                )
            )
    if scope != "triage":
        experimental = _experimental(cfg, scope)
        if experimental:
            rows.append(("эксперимент.", ", ".join(experimental) + " (docs/experimental.md)"))
    if scope == "eval":
        golden = cfg.eval.questions
        rows.append(("вопросы", f"{golden.as_posix()} (формат контракта)" if golden else "нет"))
    return rows


def format_rows(rows: list[tuple[str, str]]) -> str:
    width = max((len(k) for k, _ in rows), default=0)
    return "\n".join(f"{k:<{width}}  {v}" for k, v in rows)
