"""Конфигурация: один toml -> pydantic с ``extra="forbid"`` (опечатка в ключе — ошибка, а не тихий default).

Секции делятся на группы build / runtime / eval (artifacts_and_logging §2):
от build-группы зависит ``build_id``, runtime и eval меняются без пересборки индекса.
"""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator, model_validator

from inverum.core.errors import ConfigError
from inverum.core.hashing import stable_hash


def hidden(default: Any) -> Any:
    """Скрытая настройка: вариант пока один (одна реализация в реестре или значение только для тестов).
    В toml она закомментирована, в форме /ui не показывается, но ``--set`` и тесты её меняют."""
    return Field(default=default, json_schema_extra={"hidden": True})


def is_hidden(field: Any) -> bool:
    return isinstance(field.json_schema_extra, dict) and bool(field.json_schema_extra.get("hidden"))


ASK_LIMIT_S = 60  # лимит времени ответа POST /ask по контракту, секунды


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------- общие ----------


class PathsConfig(Section):
    var: Path = Path("var")
    models: Path = Path("models")
    templates: Path = Path("templates")  # шаблоны отчётов Jinja2: triage/, eval/
    index: Path | None = None  # каталог build-ов; None — var/builds (INDEX_DIR)


class LoggingConfig(Section):
    level: str = "INFO"  # файлы JSONL
    console: bool = True
    console_level: str | None = None  # уровень консоли; None — как level
    log_payloads: bool = True  # тексты вопросов и ответов в трейсах; ключи и токены не пишутся никогда
    levels: dict[str, str] = {}  # уровни по логгерам: {"inverum.ingest.pdf" = "DEBUG"}


# ---------- build ----------


class SourceConfig(Section):
    type: str = hidden("fs")  # коннектор
    root: Path
    include: list[str] = ["**/*.docx", "**/*.pdf"]
    exclude: list[str] = ["**/~$*"]


class TriageConfig(Section):
    """Предварительный отбор (docs/triage.md §7). Нет файла правил — правила по умолчанию."""

    enabled: bool = True
    rules: Path | None = None
    decisions: Path | None = None
    fail_on_quarantine: bool = False


class PdfConfig(Section):
    engine: str = hidden("pymupdf")
    min_chars_per_page: int = 20  # меньше — считаем, что текстового слоя нет


class IngestConfig(Section):
    on_error: Literal["skip", "fail"] = "skip"
    max_file_mb: int = 100
    pdf: PdfConfig = PdfConfig()


class NormalizeConfig(Section):
    """Нормализация после разбора. Очистка текста не настраивается (ingest/normalizers.py, ``CLEANERS``)."""

    detect_sections: bool = True  # заголовки разделов по самим строкам (ingest/sections.py)


class ChunkingConfig(Section):
    strategy: str = hidden("structural")
    max_tokens: int = 320
    min_tokens: int = 40
    overlap_sentences: int = Field(default=1, ge=0)  # перекрытие при разрезании длинного абзаца
    context_template: str = "Документ: {doc_title}. Раздел: {section_path}"
    embed_template: str = hidden("{context}\n{text}")  # подпись + текст: что уходит в эмбеддинг и BM25


class EmbeddingConfig(Section):
    type: str = hidden("sentence_transformers")  # hash — заглушка для тестов
    model: str = "intfloat/multilingual-e5-small"
    revision: str | None = None  # commit hash на HF; None — не закреплено (предупреждение в логе)
    local_files_only: bool = False
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    batch_size: int = 32
    device: str = "auto"


class LexicalIndexConfig(Section):
    """BM25 (bm25s); векторный индекс — точный перебор в numpy, настроек у него нет."""

    k1: float = 1.2
    b: float = 0.75


class AnalyzerConfig(Section):
    stemmer: Literal["snowball_ru", "none"] = "snowball_ru"
    # ЭКСПЕРИМЕНТАЛЬНО (docs/experimental.md §1). Доп. токены для дат, чисел и кодов (stage2 §1.3):
    # «01.03.2024» = «1 марта 2024», «1 млн» = «1 000 000», «№ 123-П» = «123п». Меняет build_id.
    canonical: bool = False


class IndexConfig(Section):
    lexical: LexicalIndexConfig = LexicalIndexConfig()
    analyzer: AnalyzerConfig = AnalyzerConfig()


# ---------- runtime ----------


class RetrievalConfig(Section):
    retrievers: list[Literal["bm25", "dense"]] = ["bm25", "dense"]
    rrf_k: int = Field(default=60, ge=1)  # Reciprocal Rank Fusion: Σ 1 / (rrf_k + ранг)
    candidates_per_retriever: int = 50
    k: int = 5
    # ЭКСПЕРИМЕНТАЛЬНО (docs/experimental.md). Все три по умолчанию выключены: поведение как без них.
    max_per_doc: int = Field(default=0, ge=0)  # §2: не больше N фрагментов одного документа; 0 — без ограничения
    filters: bool = False  # §3: принимать filters в /ask, /search и --path/--doc-id/--format в CLI
    highlight: bool = False  # §4: подсветка совпадений с запросом в /search и CLI search


class TimeoutsConfig(Section):
    connect_s: float = 5
    read_s: float = 60


class LLMConfig(Section):
    type: str = hidden("openai_compatible")
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3.5:9b"
    # значения из окружения (*_env): в конфиге — только имя переменной, значение читается при запуске
    # и не попадает ни в toml, ни в артефакты прогонов; пустое имя — значение не нужно
    api_key_env: str = "LLM_API_KEY"  # ключ API; для локальной Ollama переменная может быть пустой
    max_tokens: int = 600
    temperature: float = 0.0
    seed: int | None = 42
    # "none" выключает рассуждение у thinking-моделей (qwen3.5 и др.): иначе оно съедает max_tokens и
    # минуты задержки. None — поле не передаётся (для API, которые его не знают).
    reasoning_effort: str | None = "none"
    # рассуждение у GLM (z.ai) и DeepSeek выключается не reasoning_effort, а полем thinking = {"type": "disabled"};
    # None — поле не передаётся (OpenAI, Ollama)
    thinking: Literal["enabled", "disabled"] | None = None
    timeouts: TimeoutsConfig = TimeoutsConfig()
    # повторы при сетевой ошибке, таймауте, 429 и 5xx: пауза перед повтором i — retry_delay_s × 2^(i-1),
    # не больше retry_max_delay_s; при 429 с Retry-After — сколько просит провайдер, но не больше потолка
    retries: int = Field(default=2, ge=0)
    retry_delay_s: float = Field(default=0.5, ge=0)
    retry_max_delay_s: float = Field(default=8, ge=0)

    @model_validator(mode="after")
    def _pauses_fit(self) -> LLMConfig:
        """Все паузы между повторами вместе — не дольше лимита ответа /ask по контракту."""
        if self.retry_delay_s > self.retry_max_delay_s:
            raise ValueError("retry_delay_s не может быть больше retry_max_delay_s")
        worst = self.retries * self.retry_max_delay_s  # потолок: Retry-After ограничен им же
        if worst > ASK_LIMIT_S:
            raise ValueError(f"паузы между повторами до {worst:g} с (retries × retry_max_delay_s) — больше лимита "
                             f"ответа /ask {ASK_LIMIT_S} с: уменьшите retries или retry_max_delay_s")  # fmt: skip
        return self


class RerankConfig(Section):
    """Reranker (stage2 §2): переоценка кандидатов гибрида cross-encoder-ом и порог отказа до LLM (§4.4)."""

    enabled: bool = True
    type: str = hidden("cross_encoder")
    model: str = "BAAI/bge-reranker-v2-m3"
    revision: str | None = None
    local_files_only: bool = False
    candidates: int = Field(default=30, ge=1)  # сколько кандидатов гибрида переоценивается
    batch_size: int = 8
    max_length: int = 512  # вопрос + фрагмент, токенов; обрезается фрагмент
    device: str = "auto"
    min_score: float = Field(default=0.0, ge=0, le=1)  # τ_retrieval: лучший фрагмент ниже — отказ без LLM; 0 — выкл.


class AnswerConfig(Section):
    prompt: Path = Path("prompts/answer/v4")
    # ЭКСПЕРИМЕНТАЛЬНО (docs/experimental.md §5). auto: короткий фактологический вопрос и уверенный лучший
    # фрагмент — ответ фрагментом без LLM. Работает только с reranker-ом: порог задан на его шкале вероятностей.
    mode: Literal["answer", "auto"] = "answer"
    auto_min_score: float = Field(default=0.9, ge=0, le=1)
    context_budget_tokens: int = 4000
    # кэш ответов POST /ask: тот же вопрос с тем же индексом и настройками — готовый ответ без поиска и LLM.
    # Сбои (LLM или внешний источник недоступны) не кэшируются; ответ с внешними данными живёт cache_external_ttl_s
    cache: bool = True
    cache_max_entries: int = Field(default=500, ge=1)
    cache_external_ttl_s: float = Field(default=86400, ge=0)


class CbrRateConfig(Section):
    """Инструмент cbr_rate: официальный курс валют ЦБ РФ на дату и пересчёт суммы в рубли."""

    base_url: str = "https://www.cbr.ru/scripts/XML_daily.asp"
    timeout_s: float = Field(default=5, gt=0, le=5)
    currencies: dict[str, list[str]] = {
        "USD": ["доллар", "доллара", "долларов", "долларах", "долл", "$"],
        "CNY": ["юань", "юаня", "юаней", "юанях", "¥"],
        "EUR": ["евро", "€"],
    }

    @field_validator("currencies")
    @classmethod
    def _codes(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        bad = [code for code, names in value.items() if not re.fullmatch(r"[A-Z]{3}", code) or not names]
        if bad:
            raise ValueError(f"валюта — трёхбуквенный код и хотя бы одно название: {bad}")
        return value


class WikipediaConfig(Section):
    """Инструмент wikipedia: что из вопроса уходит наружу и как обращаться к MediaWiki API."""

    base_url: str = "https://ru.wikipedia.org/w/api.php"
    timeout_s: float = Field(default=5, gt=0, le=5)  # на всё обращение целиком
    max_queries: int = Field(default=2, ge=1)
    denylist: list[str] = []  # слова, которые не уходят наружу никогда
    contact_env: str = "USER_CONTACT"  # переменная с контактом владельца для User-Agent; без него Википедия — 403


class ExternalConfig(Section):
    """Внешние инструменты. Используются, только если перечислены в ``tools`` и запрос пришёл в режиме
    local_plus_external. Отдельного выключателя нет: пустой ``tools`` — наружу не уходит ничего."""

    tools: list[Literal["wikipedia", "cbr_rate"]] = []  # по порядку
    # кто решает, какие инструменты вызвать и с какими аргументами: langchain — модель за один вызов через
    # LangChain bind_tools; native — каждый инструмент сам (правила у Википедии, цитаты у курса ЦБ)
    orchestrator: Literal["native", "langchain"] = "langchain"
    tool_prompt: Path = Path("prompts/tools/v1")  # native: промпт, по которому LLM находит аргументы курса ЦБ
    # отбор фрагментов текста у инструментов с rerank = true (статьи Википедии)
    candidates: int = Field(default=30, ge=1)
    max_fragments: int = Field(default=3, ge=1)
    min_score: float = Field(default=0.03, ge=0, le=1)
    prompt: Path = Path("prompts/answer/v5")  # промпт ответа, когда среди источников есть внешние
    wikipedia: WikipediaConfig = WikipediaConfig()
    cbr_rate: CbrRateConfig = CbrRateConfig()

    @property
    def enabled(self) -> bool:
        """Внешний источник настроен: в ``tools`` есть хотя бы один инструмент (поле контракта external_enabled)."""
        return bool(self.tools)


class ServeConfig(Section):
    host: str = "127.0.0.1"
    port: int = 8000
    ui: bool = True  # интерфейс /ui (нужна группа зависимостей ui)
    restrict_folders: bool = False  # ограничить выбор папки каталогом source.root и запоминать выбор


# ---------- eval ----------


class EvalConfig(Section):
    # golden dataset: один файл на набор документов, формат контракта + наши поля (docs/contract.md §5);
    # наши вопросы — в том же файле с category = "custom"; None — без вопросов, только самопроверка
    questions: Path | None = None
    retrievers: list[Literal["bm25", "dense", "hybrid", "rerank"]] = ["bm25", "dense", "hybrid", "rerank"]
    ks: list[int] = [1, 3, 5]  # Hit@k поиска до фрагмента (вопросы с evidence_quote)
    mrr_k: int = 10
    hint_parser: str = hidden("dataset_a")  # разбор evidence_hint: стиль подсказок набора (eval/hints)
    self_check_sample: int = Field(default=200, ge=0)  # самопроверка chunk_self: сколько фрагментов; 0 — выключена
    answers: bool = True  # прогонять вопросы через LLM (статусы, отказы, ссылки, задержка)


BUILD_SECTIONS = ("source", "triage", "ingest", "normalize", "chunking", "embedding", "index")
RUNTIME_SECTIONS = ("retrieval", "rerank", "llm", "answer", "external")
EVAL_SECTIONS = ("eval",)


class AppConfig(Section):
    # файлы, из которых собран конфиг: ["fast-eval.toml", "inverum.toml"]; не настройка — пишется в манифесты
    _files: list[str] = PrivateAttr(default_factory=list)

    run_name: str = "default"
    seed: int = 42
    paths: PathsConfig = PathsConfig()
    source: SourceConfig
    triage: TriageConfig = TriageConfig()
    ingest: IngestConfig = IngestConfig()
    normalize: NormalizeConfig = NormalizeConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    index: IndexConfig = IndexConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    rerank: RerankConfig = RerankConfig()
    llm: LLMConfig = LLMConfig()
    answer: AnswerConfig = AnswerConfig()
    external: ExternalConfig = ExternalConfig()
    serve: ServeConfig = ServeConfig()
    eval: EvalConfig = EvalConfig()
    logging: LoggingConfig = LoggingConfig()

    def group(self, sections: tuple[str, ...]) -> dict[str, Any]:
        return {name: getattr(self, name).model_dump(mode="json") for name in sections}

    def build_config_hash(self) -> str:
        """Хэш build-группы. Путь к датасету не входит: содержимое учитывает отпечаток файлов."""
        data = self.group(BUILD_SECTIONS)
        data["source"].pop("root")
        for key in ("rules", "decisions"):  # важны не пути, а содержимое файлов: оно входит в build_id отдельно
            data["triage"].pop(key)
        for key in ("local_files_only", "device", "batch_size"):  # как грузить и где считать — индекс тот же
            data["embedding"].pop(key)
        return stable_hash(data)

    @property
    def files(self) -> list[str]:
        """Цепочка файлов конфига от выбранного до основного; пусто — конфиг собран не из файла (тесты)."""
        return list(self._files)

    def builds_dir(self) -> Path:
        return self.paths.index if self.paths.index is not None else self.paths.var / "builds"

    def experiments_dir(self) -> Path:
        return self.paths.var / "experiments"

    def traces_path(self) -> Path:
        """Журнал трейсов запросов CLI и сервиса (у оценки — свой, в папке эксперимента)."""
        return self.paths.var / "logs" / "traces" / "traces.jsonl"


def _parse_value(raw: str) -> Any:
    try:
        return tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        return raw  # строка без кавычек: --set llm.model=qwen3:8b


def parse_override(item: str) -> tuple[str, Any]:
    """``a.b=value`` -> ("a.b", значение в синтаксисе TOML; строку можно без кавычек)."""
    key, sep, raw = item.partition("=")
    if not sep or not key.strip():
        raise ConfigError(f"--set ожидает key=value, получено: {item!r}")
    return key.strip(), _parse_value(raw.strip())


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """``--set a.b=value``: меняет только эффективный конфиг этого запуска."""
    for item in overrides:
        key, value = parse_override(item)
        node = data
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"--set {key}: '{part}' не является секцией")
        node[leaf] = value
    return data


# Переменные окружения единого контракта проверки -> ключи конфига.
# Приоритет: toml < окружение (и .env) < --set.
ENV_KEYS: dict[str, tuple[str, ...]] = {
    "DATA_DIR": ("source.root",),
    "INDEX_DIR": ("paths.index",),
    "MODELS_DIR": ("paths.models",),
    "PORT": ("serve.port",),
    "LLM_BASE_URL": ("llm.base_url",),
    "LLM_MODEL": ("llm.model",),
}


def env_value(name: str) -> str | None:
    """Значение переменной окружения для настройки ``*_env``; пустое имя или пустое значение — None."""
    if not name:
        return None
    return (os.environ.get(name) or "").strip() or None


def load_dotenv(path: Path = Path(".env")) -> list[str]:
    """Простой разбор .env (KEY=VALUE, # комментарии). Уже заданные переменные окружения не перезаписываются."""
    if not path.exists():
        return []
    loaded = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def env_overrides(env: Mapping[str, str]) -> dict[str, str]:
    """Заданные (непустые) переменные контракта: имя переменной -> значение."""
    return {name: env[name] for name in ENV_KEYS if env.get(name, "").strip()}


def apply_env(data: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    for name, value in env_overrides(env).items():
        for key in ENV_KEYS[name]:
            node = data
            *parents, leaf = key.split(".")
            for part in parents:
                node = node.setdefault(part, {})
            node[leaf] = value.strip()  # строка; pydantic приводит к нужному типу и проверяет
    return data


# ---------- наследование конфигов ----------
#
# Файл-наследник ссылается на родителя ключом ``extends`` и переопределяет только то, что меняет:
#     extends = "inverum.toml"      # путь — от папки самого файла
#     [eval]
#     answers = false
# Разделы и словари сливаются по ключам, значение (в том числе список) заменяется целиком. Цепочка допускается.

EXTENDS = "extends"


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"конфиг не найден: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: ошибка синтаксиса toml: {e}") from None


def config_chain(path: Path) -> list[Path]:
    """Файлы от выбранного до корневого: [fast-eval.toml, inverum.toml]. Зацикливание — ошибка."""
    chain = [path]
    while (parent := _read_toml(chain[-1]).get(EXTENDS)) is not None:
        if not isinstance(parent, str):
            raise ConfigError(f"{chain[-1]}: {EXTENDS} — путь к родительскому конфигу строкой")
        path = chain[-1].parent / parent
        if any(path.resolve() == p.resolve() for p in chain):
            raise ConfigError("конфиги наследуют друг друга по кругу: " + " → ".join(p.name for p in [*chain, path]))
        chain.append(path)
    return chain


def _merge(base: dict[str, Any], child: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in child.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def read_config(path: Path) -> dict[str, Any]:
    """Значения файла с учётом наследования: родитель, поверх него наследник (без ключа ``extends``)."""
    data: dict[str, Any] = {}
    for file in reversed(config_chain(path)):
        layer = _read_toml(file)
        layer.pop(EXTENDS, None)
        data = _merge(data, layer)
    return data


def load_config(path: Path, overrides: list[str] | None = None, env: Mapping[str, str] | None = None) -> AppConfig:
    """toml (с наследованием ``extends``) -> переменные окружения (по умолчанию os.environ) -> --set."""
    data = read_config(path)
    data = apply_env(data, os.environ if env is None else env)
    data = apply_overrides(data, overrides or [])
    try:
        cfg = AppConfig.model_validate(data)
    except ValidationError as e:
        lines = [f"  {'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]
        raise ConfigError(f"{path}: ошибки конфига:\n" + "\n".join(lines)) from None
    cfg._files = [p.name for p in config_chain(path)]
    return cfg


def to_toml(data: dict[str, Any]) -> str:
    """Простая запись resolved-конфига в toml (для артефактов; только типы, которые есть в конфиге)."""

    def fmt(v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        if isinstance(v, list):
            return "[" + ", ".join(fmt(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{k} = {fmt(x)}" for k, x in v.items()) + " }"
        if v is None:
            return '""'
        s = str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{s}"'

    out: list[str] = []
    for key, value in data.items():
        if not isinstance(value, dict):
            out.append(f"{key} = {fmt(value)}")
    for key, value in data.items():
        if isinstance(value, dict):
            out.append(f"\n[{key}]")
            out.extend(f"{k} = {fmt(v)}" for k, v in value.items())
    return "\n".join(out) + "\n"


__all__ = [
    "AppConfig",
    "BUILD_SECTIONS",
    "EVAL_SECTIONS",
    "RUNTIME_SECTIONS",
    "load_config",
    "apply_overrides",
    "parse_override",
    "to_toml",
    "Field",
]
