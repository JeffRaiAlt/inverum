"""Сборка: документы -> корпус -> индексы. Единственное место, где пишется трейс сборки.

``build_id`` = хэш(build-секции конфига + отпечаток датасета + правила и решения отбора + версия кода + анализатор):
одинаковые входы дают тот же id, и повторная сборка ничего не делает.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from inverum import __version__
from inverum.core.config import BUILD_SECTIONS, AppConfig, to_toml
from inverum.core.errors import TriageQuarantine
from inverum.core.hashing import stable_hash
from inverum.core.interfaces import Embedder, RawSource
from inverum.core.models import Chunk, embed_text
from inverum.core.observability import bind_context, get_logger, log_to_file, traced, utc_now
from inverum.eval.corpus_checks import check_corpus
from inverum.index.dense import NumpyFlatIndex
from inverum.index.lexical import BM25Index
from inverum.pipeline import factory
from inverum.pipeline.artifacts import CORPUS_SCHEMA, BuildPaths, environment, read_json, write_json, write_jsonl
from inverum.pipeline.contract import doc_id_collisions
from inverum.pipeline.ingest_summary import summarize
from inverum.pipeline.selection import select_documents, triage_inputs_hash

log = get_logger(__name__)


@dataclass(frozen=True)
class BuildResult:
    build_id: str
    paths: BuildPaths
    status: Literal["created", "exists"]


def dataset_fingerprint(sources: list[RawSource]) -> str:
    return stable_hash([(s.rel_path, s.sha256) for s in sources])


@traced
def compute_build_id(cfg: AppConfig, sources: list[RawSource]) -> str:
    return stable_hash(
        {
            "config": cfg.build_config_hash(),
            "dataset": dataset_fingerprint(sources),
            "triage": triage_inputs_hash(cfg),
            "code": __version__,
            "analyzer": factory.make_analyzer(cfg).fingerprint(),
        }
    )


def expected_build_id(cfg: AppConfig) -> str:
    return compute_build_id(cfg, list(factory.make_connector(cfg).list_sources()))


class Builder:
    def __init__(self, cfg: AppConfig, embedder: Embedder | None = None) -> None:
        self.cfg = cfg
        self.embedder = embedder  # сервис передаёт уже загруженную модель, чтобы не грузить её на каждый /index

    @traced
    def build(self, force: bool = False, on_parsed: Callable[[dict[str, Any]], None] | None = None) -> BuildResult:
        """``on_parsed`` получает сводку разбора до расчёта эмбеддингов (CLI печатает её)."""
        cfg = self.cfg
        sources = list(factory.make_connector(cfg).list_sources())
        build_id = compute_build_id(cfg, sources)
        paths = BuildPaths(cfg.builds_dir() / build_id)

        if paths.manifest.exists() and read_json(paths.manifest).get("status") == "complete" and not force:
            log.info("build_exists", build_id=build_id)
            return BuildResult(build_id, paths, "exists")
        if paths.root.exists():
            shutil.rmtree(paths.root)  # незавершённая или принудительная пересборка

        manifest: dict[str, Any] = {
            "build_id": build_id,
            "created_at": utc_now(),
            "status": "incomplete",  # «complete» пишется последним
            "config_files": cfg.files,  # из каких файлов собран конфиг: наследник и его родители
            "dataset": {
                "name": cfg.run_name,
                "root": str(cfg.source.root),
                "fingerprint": dataset_fingerprint(sources),
                "files": len(sources),
            },
            "code": {"version": __version__},
            "config_hash": {"build": cfg.build_config_hash()},
            "environment": environment(),
        }
        write_json(paths.manifest, manifest)
        (paths.root / "config.build.resolved.toml").write_text(to_toml(cfg.group(BUILD_SECTIONS)), encoding="utf-8")

        timings: dict[str, float] = {}
        with log_to_file(paths.root / "logs" / "build.jsonl"), bind_context(build_id=build_id):
            log.info("build_start", files=len(sources))
            embedder = self.embedder or factory.make_embedder(cfg)

            t0 = time.perf_counter()
            selection = select_documents(cfg, sources)
            documents, trace = selection.documents, selection.trace
            triage_counts = selection.counts()
            report = {
                **selection.ingest_counts,
                "triage": triage_counts,
                "files": [
                    {k: r.get(k) for k in ("path", "status", "reason", "parser", "triage_status", "triage_rule")}
                    for r in trace
                ],
            }
            timings["ingest"] = time.perf_counter() - t0
            collisions = doc_id_collisions(documents)
            if collisions:
                log.warning("doc_id_collisions", doc_ids=sorted(collisions))
            if selection.groups or triage_counts["quarantine"]:
                msg = (
                    f"{triage_counts['quarantine']} файлов в {len(selection.groups)} группах в карантине "
                    "и не проиндексированы, см. inverum triage"
                )
                if cfg.triage.fail_on_quarantine:
                    raise TriageQuarantine(msg)
                log.warning("triage_quarantine", files=triage_counts["quarantine"], groups=len(selection.groups))

            t0 = time.perf_counter()
            chunker = factory.make_chunker(cfg, embedder.token_counter())
            chunks: list[Chunk] = []
            chunks_per_doc: dict[str, int] = {}
            for doc in documents:
                doc_chunks = chunker.chunk(doc)
                chunks_per_doc[doc.doc_id] = len(doc_chunks)
                chunks.extend(doc_chunks)
            timings["chunk"] = time.perf_counter() - t0
            for row in trace:
                if row.get("doc_id"):
                    row["chunks"] = chunks_per_doc.get(row["doc_id"], 0)

            corpus_fp = stable_hash(sorted(c.content_hash for c in chunks))
            write_jsonl(paths.documents, (d.model_dump_json() for d in documents))
            write_jsonl(paths.chunks, (c.model_dump_json() for c in chunks))
            write_jsonl(paths.root / "ingest_trace.jsonl", (json.dumps(r, ensure_ascii=False) for r in trace))
            write_json(
                paths.corpus / "corpus_manifest.json",
                {
                    "corpus_schema": CORPUS_SCHEMA,
                    "documents": len(documents),
                    "chunks": len(chunks),
                    "corpus_fingerprint": corpus_fp,
                    "chunking": cfg.chunking.model_dump(mode="json"),
                    "embed_template": cfg.chunking.embed_template,
                },
            )
            checks = check_corpus(documents, chunks, cfg.chunking.max_tokens, cfg.chunking.min_tokens)
            write_json(paths.root / "checks" / "corpus_checks.json", checks)
            if not checks["ok"]:
                log.error("corpus_checks_failed", errors={k: len(v) for k, v in checks["errors"].items() if v})
            summary = summarize(
                trace,
                documents,
                chunks,
                checks,
                seconds=timings["ingest"] + timings["chunk"],
            )
            write_json(paths.root / "ingest_report.json", {"summary": summary, **report})
            if on_parsed is not None:
                on_parsed(summary)

            t0 = time.perf_counter()
            texts = [embed_text(c, cfg.chunking.embed_template) for c in chunks]
            ids = [c.chunk_id for c in chunks]
            dense = NumpyFlatIndex()
            if chunks:
                dense.add(ids, embedder.embed(texts, kind="passage"))
            dense.save(paths.index / "dense")
            timings["embed"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            analyzer = factory.make_analyzer(cfg)
            bm25 = BM25Index(analyzer, k1=cfg.index.lexical.k1, b=cfg.index.lexical.b)
            bm25.build(ids, texts)
            bm25.save(paths.index / "bm25")
            timings["index"] = time.perf_counter() - t0
            write_json(
                paths.index_manifest,
                {
                    "embedder": {
                        "type": cfg.embedding.type,
                        "model": embedder.model_id,
                        "revision": embedder.revision,
                        "dim": embedder.dim,
                        "normalized": True,
                    },
                    "analyzer": analyzer.fingerprint(),
                    "corpus_fingerprint": corpus_fp,
                    "embed_template": cfg.chunking.embed_template,
                    "chunks": len(chunks),
                },
            )

            manifest.update(
                status="complete",
                finished_at=utc_now(),
                models={"embedder": f"{embedder.model_id}@{embedder.revision}"},
                corpus={
                    "documents": len(documents),
                    "chunks": len(chunks),
                    "fingerprint": corpus_fp,
                    "schema": CORPUS_SCHEMA,
                    "checks_ok": checks["ok"],
                },
                ingest={k: v for k, v in report.items() if k not in ("files", "triage")},
                doc_id_collisions=collisions,
                triage={**triage_counts, "groups": len(selection.groups), **triage_inputs_hash(cfg)},
                timings_s={k: round(v, 2) for k, v in timings.items()},
            )
            write_json(paths.manifest, manifest)
            log.info("build_done", documents=len(documents), chunks=len(chunks), timings_s=manifest["timings_s"])
        return BuildResult(build_id, paths, "created")
