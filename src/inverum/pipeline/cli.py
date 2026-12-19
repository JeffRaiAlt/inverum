"""CLI: inverum build | triage | search | ask | eval | report | experiments | trace | serve | api … | inspect."""

from __future__ import annotations

import json
import os
import sys
import textwrap
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Annotated, Optional

import typer

from inverum import SLOGAN
from inverum.core.config import AppConfig, env_overrides, load_config, load_dotenv
from inverum.core.errors import RagError
from inverum.core.models import Answer, ScoredChunk
from inverum.core.observability import setup_logging
from inverum.experimental.metadata_filter import FiltersDisabled, SearchFilter

app = typer.Typer(add_completion=False, no_args_is_help=True, help=f"inverum — {SLOGAN}")

CONFIGS = Path("configs")  # каталог конфигов: команды запускаются из корня проекта
DEFAULT_CONFIG = "inverum"  # основной конфиг со всеми настройками; наследники переопределяют его через extends
ConfigOpt = Annotated[
    str,
    typer.Option("-c", "--config", help="конфиг: имя из configs/ (fast-eval) или путь к toml; по умолчанию inverum"),
]
SetOpt = Annotated[Optional[list[str]], typer.Option("--set", help="переопределение key=value, можно повторять")]
BuildOpt = Annotated[Optional[str], typer.Option("--build", help="build_id; по умолчанию — build текущего конфига")]
PathOpt = Annotated[
    Optional[list[str]], typer.Option("--path", help="только файлы по шаблону пути, можно повторять: A-HR-*, Кадры/*")
]
DocOpt = Annotated[Optional[list[str]], typer.Option("--doc-id", help="только этот документ (имя без расширения)")]
FormatOpt = Annotated[Optional[list[str]], typer.Option("--format", help="только файлы формата: docx, pdf")]


def _filters(
    cfg: AppConfig, paths: list[str] | None, doc_ids: list[str] | None, formats: list[str] | None
) -> SearchFilter | None:
    """ЭКСПЕРИМЕНТАЛЬНО §3: опции --path/--doc-id/--format. Режим выключен — ошибка сразу, до загрузки моделей."""
    flt = SearchFilter(paths=paths or [], doc_ids=doc_ids or [], formats=formats or [])
    if flt.is_empty():
        return None
    if not cfg.retrieval.filters:
        raise FiltersDisabled
    return flt


def config_path(name: str) -> Path:
    """``-c fast-eval`` -> configs/fast-eval.toml; путь к toml (``-c D:/my.toml``) берётся как есть."""
    path = Path(name)
    return path if path.suffix == ".toml" or len(path.parts) > 1 else CONFIGS / f"{name}.toml"


def _load(config: str, overrides: list[str] | None) -> AppConfig:
    load_dotenv()  # .env в текущем каталоге; уже заданные переменные окружения важнее
    path = config_path(config)
    if not path.exists():
        _fail(RagError(f"конфиг не найден: {path} (команды запускаются из корня проекта)"))
    try:
        cfg = load_config(path, overrides)
    except RagError as e:  # опечатка в ключе, круг в extends — понятная ошибка, а не трассировка
        _fail(e)
    setup_logging(cfg.logging, log_file=cfg.paths.var / "logs" / "app" / "app.jsonl")
    return cfg


def _show(cfg: AppConfig, scope: str, config: str, overrides: list[str] | None, **kwargs: object) -> None:
    """Состав подключённых компонентов — в stderr, чтобы не мешать выводу результатов в файл или конвейер."""
    from inverum.pipeline.describe import describe, format_rows

    env_keys = list(env_overrides(os.environ))
    rows = describe(cfg, scope, config_path=config_path(config), overrides=overrides, env_keys=env_keys, **kwargs)  # type: ignore[arg-type]
    typer.secho(format_rows(rows), dim=True, err=True)
    typer.echo("", err=True)


def _fail(e: Exception) -> None:
    typer.secho(f"Ошибка: {e}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=2)


def _print_hits(hits: list[ScoredChunk], render: Callable[[str], str] = str, width: int = 400) -> None:
    """``render`` — как показать текст фрагмента (подсветка); по умолчанию как есть."""
    for h in hits:
        c = h.chunk
        ranks = " ".join(f"{k}#{v}" for k, v in sorted(h.ranks.items()))
        typer.secho(f"#{h.rank} {h.score:.4f}  {c.meta.get('citation')}  [{c.chunk_id}] {ranks}", bold=True)
        typer.echo(textwrap.indent(textwrap.shorten(render(c.text), width, placeholder=" …"), "    "))


def _print_answer(answer: Answer) -> None:
    color = {"answered": typer.colors.GREEN, "refused": typer.colors.YELLOW}.get(answer.status, typer.colors.RED)
    reason = f" ({answer.refusal_reason})" if answer.refusal_reason else ""
    route = " фрагмент без LLM (режим auto)" if answer.route == "search" else ""
    typer.secho(f"[{answer.status}{reason}]{route}", fg=color, bold=True)
    typer.echo(answer.text or "")
    if answer.citations:
        # показываются только процитированные фрагменты; [n] — их номер в промпте, он же место в выдаче search
        typer.echo("\nИсточники (номер — место в выдаче search):")
        for c in answer.citations:
            quote = f" — «{c.quote}»" if c.quote else ""
            typer.echo(f"  [{c.n}] {c.citation}{quote}")
    if answer.checks:
        typer.echo("Проверки: " + ", ".join(f"{k}={v}" for k, v in answer.checks.items()))
    if answer.status != "answered" and answer.hits:
        typer.echo("\nНайденные фрагменты:")
        _print_hits(answer.hits)
    typer.echo(f"\ntrace_id={answer.trace_id} timings_ms={answer.timings_ms}")


@app.command()
def build(
    set_: SetOpt = None,
    force: bool = typer.Option(False, help="пересобрать заново"),
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Разбор документов, корпус и индексы -> var/builds/<build_id>/."""
    from inverum.pipeline.build import Builder
    from inverum.pipeline.ingest_summary import format_summary

    def show_summary(summary: dict) -> None:
        typer.echo(f"\n{format_summary(summary)}\n", err=True)  # туда же, куда лог: порядок строк сохраняется

    try:
        cfg = _load(config, set_)
        _show(cfg, "build", config, set_)
        result = Builder(cfg).build(force=force, on_parsed=show_summary)
    except (RagError, FileNotFoundError) as e:
        _fail(e)
    word = "уже существует" if result.status == "exists" else "собран"
    typer.secho(f"build {result.build_id} {word}: {result.paths.root}", fg=typer.colors.GREEN)


@app.command()
def triage(
    set_: SetOpt = None,
    copy: bool = typer.Option(True, "--copy/--no-copy", help="копировать файлы групп в review/"),
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Отбор документов без индексации: отчёт и копии групп на ручной разбор -> var/triage/<triage_id>/."""
    from inverum.pipeline.selection import run_triage

    try:
        cfg = _load(config, set_)
        _show(cfg, "triage", config, set_)
        result = run_triage(cfg, copy_files=copy)
    except (RagError, FileNotFoundError) as e:
        _fail(e)
    counts = result.selection.counts()
    typer.echo(", ".join(f"{k}={v}" for k, v in counts.items()) + f"; групп на разбор: {len(result.selection.groups)}")
    if result.selection.stale:
        typer.secho(f"устаревших ручных решений: {len(result.selection.stale)}", fg=typer.colors.YELLOW)
    typer.secho(f"отчёт {result.triage_id}: {result.root / 'summary.md'}", fg=typer.colors.GREEN)


@app.command()
def search(
    query: str,
    k: int = typer.Option(5, "-k"),
    set_: SetOpt = None,
    build_id: BuildOpt = None,
    retriever: str = typer.Option(
        "auto", help="auto — как в ask (с reranker-ом, если включён) | hybrid | rerank | bm25 | dense"
    ),
    path: PathOpt = None,
    doc_id: DocOpt = None,
    fmt: FormatOpt = None,
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Поиск фрагментов без LLM; с retrieval.highlight совпадения с запросом выделены **так**."""
    from inverum.experimental.highlight import Highlighter
    from inverum.pipeline.runtime import Runtime, resolve_build

    try:
        cfg = _load(config, set_)
        paths = resolve_build(cfg, build_id)
        _show(cfg, "search", config, set_, build=paths, build_explicit=build_id is not None, retriever=retriever)
        filters = _filters(cfg, path, doc_id, fmt)
        runtime = Runtime(cfg, paths)
    except RagError as e:
        _fail(e)

    if filters is not None:  # ЭКСПЕРИМЕНТАЛЬНО §3
        runtime = runtime.filtered(filters)
    show = _print_hits
    if cfg.retrieval.highlight:  # ЭКСПЕРИМЕНТАЛЬНО §4
        show = partial(_print_hits, render=Highlighter(runtime.analyzer, query).mark, width=600)
    if retriever == "auto":
        result = runtime.planner.search(query, k)
        show(result.hits)
        typer.echo(f"\ntrace_id={result.trace_id}")
    else:
        if retriever not in runtime.retrievers:
            _fail(RagError(f"ретривер {retriever!r} не подключён; доступны: {', '.join(runtime.retrievers)}"))
        show(runtime.retrievers[retriever].retrieve(query, k))


@app.command()
def ask(
    query: str,
    set_: SetOpt = None,
    build_id: BuildOpt = None,
    path: PathOpt = None,
    doc_id: DocOpt = None,
    fmt: FormatOpt = None,
    external: bool = typer.Option(
        False, "--external", help="режим local_plus_external: внешние инструменты из external.tools"
    ),
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Ответ с цитатами или отказ."""
    from inverum.core.models import Mode
    from inverum.pipeline.contract import external_status
    from inverum.pipeline.runtime import Runtime, resolve_build

    try:
        cfg = _load(config, set_)
        paths = resolve_build(cfg, build_id)
        _show(cfg, "ask", config, set_, build=paths, build_explicit=build_id is not None)
        filters = _filters(cfg, path, doc_id, fmt)
        runtime = Runtime(cfg, paths)
    except RagError as e:
        _fail(e)
    if filters is not None:  # ЭКСПЕРИМЕНТАЛЬНО §3
        runtime = runtime.filtered(filters)
    mode: Mode = "local_plus_external" if external else "local_only"
    answer = runtime.planner.ask(query, mode=mode)
    _print_answer(answer)
    if external:
        typer.echo(f"Внешний источник: {external_status(cfg, mode, answer.external)}")


@app.command("eval")
def eval_(
    set_: SetOpt = None,
    build_id: BuildOpt = None,
    label: Optional[str] = typer.Option(None, help="метка эксперимента в журнале"),
    self_check: bool = typer.Option(True, "--self-check/--no-self-check", help="самопроверка индекса"),
    retrieval: bool = typer.Option(True, "--retrieval/--no-retrieval", help="поиск по вопросам golden dataset"),
    answers: bool = typer.Option(True, "--answers/--no-answers", help="прогонять вопросы через LLM"),
    questions: Optional[Path] = typer.Option(
        None, help="golden dataset в формате контракта вместо eval.questions -> HitRate@5, run.jsonl"
    ),
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Оценка: BM25 vs dense vs hybrid, самопроверки, отказы -> var/experiments/<exp_id>/."""
    from inverum.pipeline.experiment import run_experiment
    from inverum.pipeline.runtime import resolve_build

    try:
        cfg = _load(config, set_)
        if questions is not None:
            cfg.eval.questions = questions
        paths = resolve_build(cfg, build_id)
        _show(cfg, "eval", config, set_, build=paths, build_explicit=build_id is not None)
        result = run_experiment(cfg, paths, label=label, with_answers=answers, with_self_check=self_check,
                                with_retrieval=retrieval)  # fmt: skip
    except RagError as e:
        _fail(e)
    from inverum.eval.report import summary_lines

    for line in summary_lines(result.metrics):
        typer.echo(line)
    typer.secho(f"эксперимент {result.exp_id}: {result.root / 'results'}", fg=typer.colors.GREEN)
    typer.echo(f"HTML-отчёт: inverum report {result.root}")


@app.command()
def report(
    experiment: Optional[str] = typer.Argument(None, help="папка эксперимента или exp_id; по умолчанию — последний"),
    open_: bool = typer.Option(False, "--open", help="открыть отчёт в браузере"),
    set_: SetOpt = None,
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """HTML-страница эксперимента из его данных -> results/report.html. Шаблон — paths.templates/eval."""
    from inverum.eval.html_report import write_html

    cfg = _load(config, set_)
    base = cfg.experiments_dir()
    if experiment is None:
        found = sorted((p for p in base.glob("*") if (p / "results" / "metrics.json").exists()),
                       key=lambda p: p.stat().st_mtime)  # fmt: skip
        if not found:
            _fail(RagError(f"в {base} нет экспериментов"))
        root = found[-1]
    else:
        root = Path(experiment) if Path(experiment).exists() else base / experiment
    if not (root / "results" / "metrics.json").exists():
        _fail(RagError(f"не найден {root / 'results' / 'metrics.json'}"))
    page = write_html(root, cfg.paths.templates / "eval")
    typer.secho(f"отчёт: {page}", fg=typer.colors.GREEN)
    if open_:
        import webbrowser

        webbrowser.open(page.resolve().as_uri())


@app.command()
def rate(
    on: str = typer.Argument(..., help="дата: 10.12.2026 или 2026-12-10"),
    currency: str = typer.Argument(..., help="код валюты: USD, CNY, EUR"),
    amount: Optional[str] = typer.Argument(None, help="сумма в валюте для пересчёта в рубли"),
    set_: SetOpt = None,
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Курс ЦБ РФ на дату и пересчёт суммы — тот же инструмент, что в ask, но с готовыми
    аргументами: plan и LLM не вызываются. Наружу уходит только дата."""
    from datetime import date, datetime
    from decimal import Decimal, InvalidOperation

    from inverum.pipeline.factory import make_cbr_rate

    cfg = _load(config, set_)
    try:
        day = date.fromisoformat(on) if "-" in on else datetime.strptime(on, "%d.%m.%Y").date()
        value = Decimal(amount.replace(" ", "").replace(",", ".")) if amount else None
    except (ValueError, InvalidOperation) as e:
        _fail(RagError(f"дата ДД.ММ.ГГГГ и сумма числом: {e}"))
    code = currency.upper()
    c = cfg.external.cbr_rate
    if code not in c.currencies:
        _fail(RagError(f"валюты {code} нет в external.cbr_rate.currencies: {sorted(c.currencies)}"))
    tool = make_cbr_rate(cfg, embedder=None, llm=None)
    result = tool.rate(day, code, value)
    if result.status != "ok":
        _fail(RagError(f"{result.status}: {result.detail}"))
    chunk = result.chunks[0]
    typer.echo(chunk.text)
    typer.secho(f"источник: {chunk.meta['source_path']}", dim=True)


@app.command()
def experiments(
    last: int = typer.Option(10, "--last", "-n", help="сколько последних прогонов показать"),
    retriever: str = typer.Option("rerank", help="чьи метрики поиска показать: bm25 | dense | hybrid | rerank"),
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Журнал оценок (var/registry/experiments.jsonl): метка, exp_id, build, HitRate@5 и Recall@5 поиска,
    доля ответов со статусом как в эталоне (если ответы оценивались)."""
    cfg = _load(config, None)
    registry = cfg.paths.var / "registry" / "experiments.jsonl"
    if not registry.exists():
        _fail(RagError(f"оценок ещё не было: нет {registry}"))
    lines = registry.read_text(encoding="utf-8").splitlines()[-last:]
    cols = [f"docs.{retriever}.hit_rate@5", f"docs.{retriever}.recall@5", "status_agreement"]
    typer.secho(f"{'время (UTC)':<17} {'метка':<14} {'exp_id':<16} {'build':<13} hit@5  rec@5  статусы", bold=True)
    for row in map(json.loads, lines):
        m = row.get("metrics", {})
        values = "  ".join(f"{m[c]:.3f}" if isinstance(m.get(c), (int, float)) else "  —  " for c in cols)
        ts = row["ts"][:16].replace("T", " ")
        typer.echo(f"{ts:<17} {str(row.get('label') or '—'):<14} {row['exp_id']:<16} {row['build_id']:<13} {values}")


@app.command()
def trace(
    trace_id: Optional[str] = typer.Argument(None, help="trace_id из ответа; по умолчанию — последние запросы"),
    last: int = typer.Option(1, "--last", "-n", help="сколько последних запросов показать"),
    as_json: bool = typer.Option(False, "--json", help="трейс целиком, как он записан"),
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Что происходило в запросе: стадии retrieve → (external) → gate → context → llm → validate и их данные.
    Запросы CLI и сервиса пишутся в один журнал, поэтому trace_id из /ask или /ui тоже подходит."""
    from inverum.core.observability import read_traces

    cfg = _load(config, None)
    found = read_traces(cfg.traces_path(), trace_id, last)
    if not found:
        _fail(RagError(f"трейс {trace_id} не найден в {cfg.traces_path()}" if trace_id else "трейсов ещё нет"))
    for t in found:
        if as_json:
            typer.echo(json.dumps(t, ensure_ascii=False, indent=2))
            continue
        result = t.get("result", {})
        typer.secho(f"{t['trace_id']}  {t['ts'][:19]}  «{t.get('query', {}).get('text', '')}»", bold=True)
        for s in t.get("stages", []):
            extra = {k: v for k, v in s.items() if k not in ("stage", "status", "ms")}
            details = textwrap.shorten(", ".join(f"{k}={v}" for k, v in extra.items()), 300, placeholder=" …")
            typer.echo(f"  {s['stage']:<9} {s.get('status', ''):<6} {s.get('ms', ''):>6}  {details}")
        reason = f" ({result['refusal_reason']})" if result.get("refusal_reason") else ""
        typer.echo(f"  итог: {result.get('status')}{reason}, всего {t.get('timings_ms', {}).get('total')} мс")


@app.command()
def serve(set_: SetOpt = None, config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """HTTP-сервис по контракту: GET /health, POST /index, POST /ask (+ /search, /ready, Swagger /docs)."""
    import uvicorn

    from inverum.pipeline.service import ServiceState, create_app

    try:
        cfg = _load(config, set_)
        state = ServiceState.start(cfg, config_path=config_path(config))
    except RagError as e:
        _fail(e)
    build = state.runtime.paths if state.runtime else None
    _show(cfg, "serve", config, set_, build=build)
    if build is None:
        typer.secho("индекс не построен: вызовите POST /index", fg=typer.colors.YELLOW, err=True)
    typer.secho(f"http://{cfg.serve.host}:{cfg.serve.port}/docs", fg=typer.colors.GREEN, err=True)
    if cfg.serve.ui:
        typer.secho(f"http://{cfg.serve.host}:{cfg.serve.port}/ui", fg=typer.colors.GREEN, err=True)
    uvicorn.run(create_app(state), host=cfg.serve.host, port=cfg.serve.port, log_config=None)


@app.command()
def inspect(
    doc: str = typer.Option(..., help="часть пути документа"),
    set_: SetOpt = None,
    build_id: BuildOpt = None,
    chunks: bool = typer.Option(True, "--chunks/--no-chunks"),
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Блоки и чанки документа из build: ручной контроль разбора."""
    from inverum.pipeline.artifacts import read_chunks, read_documents
    from inverum.pipeline.runtime import resolve_build

    try:
        paths = resolve_build(_load(config, set_), build_id)
    except RagError as e:
        _fail(e)
    docs = [d for d in read_documents(paths) if doc.lower() in d.source_path.lower()]
    if not docs:
        _fail(RagError(f"в build нет документа, путь которого содержит {doc!r}"))
    all_chunks = read_chunks(paths) if chunks else []
    for d in docs:
        typer.secho(f"\n=== {d.source_path}  [{d.doc_id}]  «{d.title}»", bold=True)
        typer.echo(f"meta: {d.meta}")
        for b in d.blocks:
            where = f"с.{b.page} " if b.page else ""
            path = " › ".join(b.section_path)
            text = textwrap.shorten(b.text, 160, placeholder=" …")
            typer.echo(f"{b.block_id.rsplit(':', 1)[-1]} {b.type.value:<9} {where}[{path}] {text}")
        for c in (c for c in all_chunks if c.doc_id == d.doc_id):
            tokens = c.meta.get("tokens", {})
            typer.secho(f"\n--- {c.chunk_id}  tokens={tokens}  {c.meta.get('citation')}", fg=typer.colors.CYAN)
            typer.echo(textwrap.indent(c.text, "    "))


# ---------- inverum api …: запросы к запущенному сервису ----------

api = typer.Typer(
    no_args_is_help=True, help="Запросы к запущенному сервису (inverum serve): ответ печатается как JSON."
)
app.add_typer(api, name="api")
UrlOpt = Annotated[
    Optional[str], typer.Option("--url", help="адрес сервиса; по умолчанию serve.host и serve.port из конфига")
]


def _client(config: str, url: str | None) -> tuple[object, Callable[[Callable[[], object]], None]]:
    from inverum.client import ApiClient, ApiError

    load_dotenv()
    if url is None:
        path = config_path(config)
        cfg = load_config(path) if path.exists() else None
        host = cfg.serve.host if cfg else "127.0.0.1"
        url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{cfg.serve.port if cfg else 8000}"
    client = ApiClient(url)

    def run(call: Callable[[], object]) -> None:
        try:
            typer.echo(json.dumps(call(), ensure_ascii=False, indent=2))
        except ApiError as e:
            _fail(e)

    return client, run


def _api_filters(paths: list[str] | None, doc_ids: list[str] | None) -> dict[str, list[str]] | None:
    """ЭКСПЕРИМЕНТАЛЬНО §3: фильтры передаются сервису; включены ли они там, решает сервис."""
    flt = {k: v for k, v in (("paths", paths), ("doc_ids", doc_ids)) if v}
    return flt or None


@api.command("health")
def api_health(url: UrlOpt = None, config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """GET /health: сервис жив, готов ли индекс."""
    client, run = _client(config, url)
    run(client.health)  # type: ignore[attr-defined]


@api.command("ready")
def api_ready(url: UrlOpt = None, config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """GET /ready: готовность индекса и доступность LLM."""
    client, run = _client(config, url)
    run(client.ready)  # type: ignore[attr-defined]


@api.command("index")
def api_index(
    url: UrlOpt = None,
    data_dir: Optional[str] = typer.Option(None, help="папка документов; по умолчанию DATA_DIR сервиса"),
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """POST /index: построить индекс (готовый для тех же документов и настроек подхватывается за секунды)."""
    client, run = _client(config, url)
    run(lambda: client.index(data_dir))  # type: ignore[attr-defined]


@api.command("ask")
def api_ask(
    question: str,
    url: UrlOpt = None,
    top_k: int = typer.Option(5, "--top-k", "-k"),
    external: bool = typer.Option(False, "--external", help="mode=local_plus_external: дополнить Википедией"),
    path: PathOpt = None,
    doc_id: DocOpt = None,
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """POST /ask: ответ по схеме контракта."""
    client, run = _client(config, url)
    run(lambda: client.ask(question, external, top_k, _api_filters(path, doc_id)))  # type: ignore[attr-defined]


@api.command("search")
def api_search(
    query: str,
    url: UrlOpt = None,
    k: int = typer.Option(5, "-k"),
    path: PathOpt = None,
    doc_id: DocOpt = None,
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """POST /search: найденные фрагменты без LLM."""
    client, run = _client(config, url)
    run(lambda: client.search(query, k, _api_filters(path, doc_id)))  # type: ignore[attr-defined]


@api.command("set")
def api_set(
    values: list[str] = typer.Argument(..., help="ключ=значение, как в --set: retrieval.k=7"),
    url: UrlOpt = None,
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """PUT /admin/config: изменить настройки работающего сервиса (до его перезапуска)."""
    from inverum.core.config import parse_override

    try:
        changes = dict(parse_override(v) for v in values)
    except RagError as e:
        _fail(e)
    client, run = _client(config, url)
    run(lambda: {k: v for k, v in client.configure(changes).items() if k != "fields"})  # type: ignore[attr-defined]


def main() -> None:
    """Точка входа `inverum`: вывод в UTF-8 и в консоли Windows, и в перенаправленном потоке."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    app()


if __name__ == "__main__":
    main()
