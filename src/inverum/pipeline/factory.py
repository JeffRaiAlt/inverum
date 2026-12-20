"""Фабрика компонентов: единственное место, где конфиг превращается в конкретные классы.

Подпакеты-реализации друг о друге не знают; связывает их только этот модуль.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from inverum.answer.answerer import Answerer
from inverum.answer.planner import ExternalServices, Planner
from inverum.answer.prompts import PromptTemplate
from inverum.chunking.structural import StructuralChunker
from inverum.core.config import AppConfig, LLMConfig, env_value
from inverum.core.interfaces import (
    Chunker,
    Connector,
    Embedder,
    ExternalTool,
    HintParser,
    LLMClient,
    Normalizer,
    Parser,
    Reranker,
    Route,
    TokenCounter,
)
from inverum.core.models import embed_text
from inverum.core.observability import JsonlTraceSink, traced
from inverum.core.registry import Registry
from inverum.eval.hints.dataset_a import DatasetAHintParser
from inverum.experimental.auto_answer import AutoAnswerer
from inverum.experimental.fact_terms import FactAnalyzer
from inverum.external import cbr_rate, wikipedia
from inverum.external.cbr_rate import CbrRateTool
from inverum.external.terms import TermExtractor
from inverum.external.tool_args import LLMArgsExtractor
from inverum.external.wikipedia import WikipediaTool
from inverum.index.analyzer import Analyzer
from inverum.index.embedders import HashEmbedder, SentenceTransformerEmbedder
from inverum.index.rerankers import CrossEncoderReranker
from inverum.ingest.connector import FsConnector
from inverum.ingest.docx_parser import DocxParser
from inverum.ingest.ingestor import Ingestor
from inverum.ingest.normalizers import CLEANERS
from inverum.ingest.pdf_parser import PdfParser
from inverum.ingest.sections import SectionDetector
from inverum.llm.openai_compatible import OpenAICompatibleClient

CONNECTORS: Registry[Connector] = Registry("коннектор")
CONNECTORS.register(
    "fs",
    lambda cfg: FsConnector(
        cfg.source.root, cfg.source.include, cfg.source.exclude, skip_links=cfg.serve.restrict_folders
    ),
)

PDF_ENGINES: Registry[Parser] = Registry("движок PDF")
PDF_ENGINES.register("pymupdf", lambda cfg: PdfParser(min_chars_per_page=cfg.ingest.pdf.min_chars_per_page))

EMBEDDERS: Registry[Embedder] = Registry("embedder")
EMBEDDERS.register(
    "sentence_transformers",
    lambda cfg: SentenceTransformerEmbedder(
        model=cfg.embedding.model,
        revision=cfg.embedding.revision,
        query_prefix=cfg.embedding.query_prefix,
        passage_prefix=cfg.embedding.passage_prefix,
        batch_size=cfg.embedding.batch_size,
        device=cfg.embedding.device,
        cache_folder=str(cfg.paths.models),
        local_files_only=cfg.embedding.local_files_only,
    ),
)
EMBEDDERS.register("hash", lambda cfg: HashEmbedder())

CHUNKERS: Registry[Chunker] = Registry("chunker")
CHUNKERS.register(
    "structural",
    lambda cfg, counter: StructuralChunker(
        counter=counter,
        max_tokens=cfg.chunking.max_tokens,
        min_tokens=cfg.chunking.min_tokens,
        overlap_sentences=cfg.chunking.overlap_sentences,
        context_template=cfg.chunking.context_template,
        embed_template=cfg.chunking.embed_template,
    ),
)

RERANKERS: Registry[Reranker] = Registry("reranker")
RERANKERS.register(
    "cross_encoder",
    lambda cfg: CrossEncoderReranker(
        model=cfg.rerank.model,
        text_of=lambda chunk: embed_text(chunk, cfg.chunking.embed_template),  # с контекстом документа (§2.3)
        revision=cfg.rerank.revision,
        batch_size=cfg.rerank.batch_size,
        max_length=cfg.rerank.max_length,
        device=cfg.rerank.device,
        cache_folder=str(cfg.paths.models),
        local_files_only=cfg.rerank.local_files_only,
    ),
)

LLM_CLIENTS: Registry[LLMClient] = Registry("LLM-клиент")
LLM_CLIENTS.register(
    "openai_compatible",
    lambda cfg: OpenAICompatibleClient(
        base_url=cfg.llm.base_url,
        model=cfg.llm.model,
        api_key_env=cfg.llm.api_key_env or None,
        connect_timeout_s=cfg.llm.timeouts.connect_s,
        read_timeout_s=cfg.llm.timeouts.read_s,
        retries=cfg.llm.retries,
        retry_delay_s=cfg.llm.retry_delay_s,
        retry_max_delay_s=cfg.llm.retry_max_delay_s,
        reasoning_effort=cfg.llm.reasoning_effort,
        thinking=cfg.llm.thinking,
    ),
)


@traced
def make_wikipedia(cfg: AppConfig, embedder: Embedder, llm: LLMClient | None) -> WikipediaTool:
    w = cfg.external.wikipedia
    return WikipediaTool(
        TermExtractor(w.max_queries, w.denylist),
        make_chunker(cfg, embedder.token_counter()),
        base_url=w.base_url,
        timeout_s=w.timeout_s,
        contact=env_value(w.contact_env),
        contact_env=w.contact_env,
    )


@traced
def make_cbr_rate(cfg: AppConfig, embedder: Embedder | None, llm: LLMClient | None) -> CbrRateTool:
    """Аргументы без LangChain (native) находит LLM по своему промпту, код проверяет привязку к цитатам."""
    c = cfg.external.cbr_rate
    llm = llm if llm is not None else make_llm(cfg)
    extractor = LLMArgsExtractor(llm, PromptTemplate(cfg.external.tool_prompt), cbr_rate.spec(c.currencies))
    return CbrRateTool(extractor, base_url=c.base_url, timeout_s=c.timeout_s)


# инструмент = один класс ExternalTool; включается именем в external.tools
EXTERNAL_TOOLS: Registry[ExternalTool] = Registry("внешний инструмент")
EXTERNAL_TOOLS.register("wikipedia", make_wikipedia)
EXTERNAL_TOOLS.register("cbr_rate", make_cbr_rate)

# описание инструмента для модели (external.orchestrator = "langchain"): имя -> (инструмент, конфиг) -> Route
ROUTES: dict[str, Callable[[Any, AppConfig], Route]] = {
    "wikipedia": lambda tool, cfg: wikipedia.langchain_route(tool, make_analyzer(cfg).tokenize),
    "cbr_rate": lambda tool, cfg: cbr_rate.langchain_route(tool),
}


# разбор evidence_hint: у каждого golden dataset свой стиль подсказок, свой класс (core/interfaces.HintParser)
HINT_PARSERS: Registry[HintParser] = Registry("разбор evidence_hint")
HINT_PARSERS.register("dataset_a", lambda cfg: DatasetAHintParser())


def make_connector(cfg: AppConfig) -> Connector:
    return CONNECTORS.create(cfg.source.type, cfg=cfg)


def make_ingestor(cfg: AppConfig) -> Ingestor:
    normalizers: list[Normalizer] = [cls() for cls in CLEANERS]
    if cfg.normalize.detect_sections:  # последним: заголовки ищутся по уже очищенным строкам
        normalizers.append(SectionDetector())
    return Ingestor(
        parsers={"docx": DocxParser(), "pdf": PDF_ENGINES.create(cfg.ingest.pdf.engine, cfg=cfg)},
        normalizers=normalizers,
        on_error=cfg.ingest.on_error,
        max_file_mb=cfg.ingest.max_file_mb,
    )


def make_analyzer(cfg: AppConfig) -> Analyzer:
    if cfg.index.analyzer.canonical:  # ЭКСПЕРИМЕНТАЛЬНО §1
        return FactAnalyzer(cfg.index.analyzer.stemmer)
    return Analyzer(cfg.index.analyzer.stemmer)


def make_reranker(cfg: AppConfig) -> Reranker | None:
    return RERANKERS.create(cfg.rerank.type, cfg=cfg) if cfg.rerank.enabled else None


def make_embedder(cfg: AppConfig) -> Embedder:
    return EMBEDDERS.create(cfg.embedding.type, cfg=cfg)


def make_chunker(cfg: AppConfig, counter: TokenCounter) -> Chunker:
    return CHUNKERS.create(cfg.chunking.strategy, cfg=cfg, counter=counter)


def make_llm(cfg: AppConfig) -> LLMClient:
    return LLM_CLIENTS.create(cfg.llm.type, cfg=cfg)


def make_hint_parser(cfg: AppConfig) -> HintParser:
    return HINT_PARSERS.create(cfg.eval.hint_parser, cfg=cfg)


@traced
def make_external(
    cfg: AppConfig, embedder: Embedder, reranker: Reranker | None, llm: LLMClient | None = None
) -> ExternalServices | None:
    if not cfg.external.enabled:
        return None
    return ExternalServices(
        tools=[EXTERNAL_TOOLS.create(name, cfg=cfg, embedder=embedder, llm=llm) for name in cfg.external.tools],
        reranker=reranker,
        audit=JsonlTraceSink(cfg.paths.var / "logs" / "external_audit.jsonl"),
        candidates=cfg.external.candidates,
        max_fragments=cfg.external.max_fragments,
        min_score=cfg.external.min_score,
    )


@traced
def make_planner(cfg: AppConfig, **parts: Any) -> Planner:
    external: ExternalServices | None = parts.get("external")
    if cfg.external.orchestrator == "langchain" and external is not None:
        from langchain_openai import ChatOpenAI  # импорт здесь: без внешних инструментов LangChain не грузится

        from inverum.answer.langchain_planner import LangChainPlanner

        routes = {t.name: ROUTES[t.name](t, cfg) for t in external.tools if t.name in ROUTES}
        chat = ChatOpenAI(  # тот же API и модель, что у ответа; ключ — из переменной llm.api_key_env
            base_url=cfg.llm.base_url,
            model=cfg.llm.model,
            api_key=env_value(cfg.llm.api_key_env) or "none",  # Ollama ключ не проверяет, а клиенту он обязателен
            temperature=0,
            timeout=cfg.llm.timeouts.read_s,
            max_retries=cfg.llm.retries,
            extra_body=reasoning_fields(cfg.llm) or None,
        )
        return LangChainPlanner(chat=chat, routes=routes, **parts)
    return Planner(**parts)


def reasoning_fields(llm: LLMConfig) -> dict[str, Any]:
    """Поля запроса, которые выключают рассуждение: у разных провайдеров — разные. None — поле не передаётся."""
    fields: dict[str, Any] = {}
    if llm.reasoning_effort is not None:
        fields["reasoning_effort"] = llm.reasoning_effort
    if llm.thinking is not None:
        fields["thinking"] = {"type": llm.thinking}
    return fields


@traced
def make_answerer(cfg: AppConfig, reranked_by: str | None, **parts: Any) -> Answerer:
    if cfg.answer.mode == "auto" and reranked_by:  # ЭКСПЕРИМЕНТАЛЬНО §5: порог задан на шкале reranker-а
        return AutoAnswerer(auto_min_score=cfg.answer.auto_min_score, scored_by=reranked_by, **parts)
    return Answerer(**parts)
