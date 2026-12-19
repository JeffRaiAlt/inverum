"""Рантайм: загрузка готового build и сборка поиска и ответа по runtime-секциям конфига.

Здесь же — обёртка ``retrieve(query, k=4)`` из задания.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from inverum.answer.context import ContextBuilder
from inverum.answer.prompts import PromptTemplate
from inverum.answer.validators import VALIDATORS
from inverum.core.config import AppConfig
from inverum.core.errors import BuildNotFound, IndexMismatch
from inverum.core.interfaces import Embedder, GenParams, LLMClient, Reranker, Retriever
from inverum.core.models import Chunk
from inverum.core.observability import JsonlTraceSink, TraceSink, get_logger, traced
from inverum.experimental.doc_limit import DocLimitRetriever
from inverum.experimental.metadata_filter import FilteredRetriever, FiltersDisabled, SearchFilter
from inverum.index.dense import NumpyFlatIndex
from inverum.index.lexical import BM25Index
from inverum.index.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankingRetriever
from inverum.pipeline import factory
from inverum.pipeline.artifacts import BuildPaths, open_build, read_chunks, read_json
from inverum.pipeline.build import expected_build_id

log = get_logger(__name__)


@traced
def resolve_build(cfg: AppConfig, build_id: str | None) -> BuildPaths:
    """Явный ``--build`` или build, соответствующий текущему конфигу и датасету."""
    if build_id is None:
        try:
            build_id = expected_build_id(cfg)
        except FileNotFoundError as e:
            raise BuildNotFound(f"{e}; укажите --build <id>") from None
        if not (cfg.builds_dir() / build_id).exists():
            raise BuildNotFound(f"для текущего конфига и датасета нет build {build_id}: выполните `inverum build`")
    return open_build(cfg.builds_dir(), build_id)


class Runtime:
    def __init__(
        self,
        cfg: AppConfig,
        paths: BuildPaths,
        llm: LLMClient | None = None,
        embedder: Embedder | None = None,
        trace_sink: TraceSink | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.cfg = cfg
        self.paths = paths
        self.build_id = paths.build_id
        manifest = read_json(paths.index_manifest)
        self._check_index(manifest)

        self.documents = int(read_json(paths.manifest).get("corpus", {}).get("documents", 0))
        chunks = read_chunks(paths)
        self.chunks: dict[str, Chunk] = {c.chunk_id: c for c in chunks}
        self.embedder = embedder or factory.make_embedder(cfg)
        self.analyzer = factory.make_analyzer(cfg)
        bm25 = BM25Retriever(BM25Index.load(paths.index / "bm25", self.analyzer), self.chunks)
        dense = DenseRetriever(self.embedder, NumpyFlatIndex.load(paths.index / "dense"), self.chunks)
        self.reranker = reranker if reranker is not None or not cfg.rerank.enabled else factory.make_reranker(cfg)
        self.llm = llm if llm is not None else factory.make_llm(cfg)
        self.external = factory.make_external(cfg, self.embedder, self.reranker, self.llm)
        self._sink = trace_sink or JsonlTraceSink(cfg.traces_path())
        self._base: dict[str, Retriever] = {"bm25": bm25, "dense": dense}
        self._assemble(self._base, {"build_id": self.build_id})
        log.info("index_loaded", build_id=self.build_id, chunks=len(self.chunks))

    @traced
    def _assemble(self, base: Mapping[str, Retriever], trace_header: Mapping[str, Any]) -> None:
        """Цепочка запроса поверх базовых ретриверов: гибрид -> reranker -> ответ. Модели уже загружены."""
        cfg = self.cfg
        main: Retriever = HybridRetriever(
            [base[name] for name in cfg.retrieval.retrievers],
            k_rrf=cfg.retrieval.rrf_k,
            candidates_per_retriever=cfg.retrieval.candidates_per_retriever,
        )
        chain: dict[str, Retriever] = {main.name: main}
        found = cfg.retrieval.candidates_per_retriever * len(cfg.retrieval.retrievers)
        if self.reranker is not None and cfg.rerank.candidates > found:
            log.warning("rerank_candidates_exceed_found", rerank_candidates=cfg.rerank.candidates, found=found)
        if self.reranker is not None and cfg.retrieval.k > cfg.rerank.candidates:
            log.warning("k_exceeds_rerank_candidates", k=cfg.retrieval.k, rerank_candidates=cfg.rerank.candidates)
        if self.reranker is not None:
            main = RerankingRetriever(main, self.reranker, candidates=cfg.rerank.candidates)
            chain[main.name] = main
        if cfg.retrieval.max_per_doc:  # ЭКСПЕРИМЕНТАЛЬНО §2
            chain = self._limit_per_doc(chain)
        self.retrievers: dict[str, Retriever] = {**base, **chain}
        answerer = factory.make_answerer(
            cfg,
            reranked_by=chain[main.name].name if self.reranker is not None else None,
            llm=self.llm,
            prompt=PromptTemplate(cfg.answer.prompt),
            external_prompt=PromptTemplate(cfg.external.prompt) if self.external else None,
            context_builder=ContextBuilder(cfg.answer.context_budget_tokens),
            validators=VALIDATORS,  # все проверки всегда: они дешёвые и статус не меняют
            gen_params=GenParams(temperature=cfg.llm.temperature, max_tokens=cfg.llm.max_tokens, seed=cfg.llm.seed),
            log_payloads=cfg.logging.log_payloads,
        )
        self.planner = factory.make_planner(
            cfg,
            retriever=chain[main.name],
            answerer=answerer,
            external=self.external,
            trace_sink=self._sink,
            k=cfg.retrieval.k,
            min_score=cfg.rerank.min_score if self.reranker is not None else 0.0,
            log_payloads=cfg.logging.log_payloads,
            trace_header=trace_header,
        )

    @traced
    def _check_index(self, manifest: dict) -> None:
        """Индекс должен быть построен той же моделью и тем же анализатором, что указаны в конфиге."""
        emb = manifest["embedder"]
        cfg = self.cfg
        if emb["type"] != cfg.embedding.type or (cfg.embedding.type != "hash" and emb["model"] != cfg.embedding.model):
            raise IndexMismatch(
                f"индекс построен {emb['type']}:{emb['model']}, в конфиге {cfg.embedding.type}:{cfg.embedding.model}"
            )
        if cfg.embedding.revision and emb.get("revision") != cfg.embedding.revision:
            raise IndexMismatch(f"revision модели: индекс {emb.get('revision')}, конфиг {cfg.embedding.revision}")
        analyzer = factory.make_analyzer(cfg).fingerprint()
        if manifest["analyzer"] != analyzer:
            raise IndexMismatch("анализатор BM25 в конфиге отличается от того, которым построен индекс")

    @traced
    def retrieve(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        """Обёртка из задания: гибридный поиск, k лучших фрагментов с оценкой."""
        return [(h.chunk, h.score) for h in self.retrievers["hybrid"].retrieve(query, k)]

    # ---------- ЭКСПЕРИМЕНТАЛЬНО: только подключение, сами режимы — в inverum.experimental ----------

    def _limit_per_doc(self, chain: Mapping[str, Retriever]) -> dict[str, Retriever]:
        """§2. Запас кандидатов: у гибрида — всё найденное, у reranker-а — сколько он и так переоценивает."""
        retrieval = self.cfg.retrieval
        found = retrieval.candidates_per_retriever * len(retrieval.retrievers)
        return {
            name: DocLimitRetriever(r, retrieval.max_per_doc, found if name == "hybrid" else self.cfg.rerank.candidates)
            for name, r in chain.items()
        }

    @traced
    def filtered(self, filters: SearchFilter) -> Runtime:
        """§3. Тот же рантайм (модели и индексы общие), который ищет только среди подходящих документов."""
        if not self.cfg.retrieval.filters:
            raise FiltersDisabled
        view = copy.copy(self)
        base = {name: FilteredRetriever(r, filters, len(self.chunks)) for name, r in self._base.items()}
        view._assemble(base, {"build_id": self.build_id, "filters": filters.model_dump(exclude_defaults=True)})
        return view


@traced
def open_runtime(cfg: AppConfig, build_id: str | None = None, **kwargs: object) -> Runtime:
    return Runtime(cfg, resolve_build(cfg, build_id), **kwargs)  # type: ignore[arg-type]


__all__ = ["Runtime", "open_runtime", "resolve_build", "Path"]
