"""Отбор документов для сборки: фаза 1 -> разбор -> фаза 2 (docs/triage.md §2, §8).

Одна и та же функция работает в ``inverum build`` (индексируются только ``keep``)
и в ``inverum triage`` (ничего не индексируется, пишется отчёт для ручного разбора).
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inverum import __version__
from inverum.core.config import AppConfig
from inverum.core.hashing import sha256_file, stable_hash
from inverum.core.interfaces import RawSource
from inverum.core.models import Document, TriageDecision
from inverum.core.observability import get_logger, traced, utc_now
from inverum.pipeline import factory
from inverum.triage.report import write_report
from inverum.triage.rules import TriageRules, load_decisions, load_rules
from inverum.triage.triage import Candidate, Group, Triage

log = get_logger(__name__)

STATUSES = ("keep", "duplicate", "skip", "quarantine", "drop", "failed")


@dataclass
class Selection:
    decisions: list[TriageDecision]  # по всем файлам источника, по пути
    documents: list[Document]  # только keep
    trace: list[dict[str, Any]]  # строка на файл: разбор + решение отбора
    ingest_counts: dict[str, int]  # ok / skipped / failed среди разобранных
    groups: list[Group]
    texts: dict[str, str] = field(default_factory=dict)  # тексты файлов из групп (для group.md)
    stale: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out = {s: 0 for s in STATUSES}
        for d in self.decisions:
            out[d.status] += 1
        return out


def triage_inputs_hash(cfg: AppConfig) -> dict[str, str]:
    """Содержимое файлов правил и решений; входит в build_id и triage_id."""

    def file_hash(path: Path | None) -> str:
        return sha256_file(path) if path is not None and path.exists() else "none"

    if not cfg.triage.enabled:
        return {"enabled": "false"}
    return {"rules": file_hash(cfg.triage.rules), "decisions": file_hash(cfg.triage.decisions)}


def make_triage(cfg: AppConfig) -> Triage:
    if not cfg.triage.enabled:
        return Triage(TriageRules())  # без правил: всё, что разобралось, — keep
    return Triage(load_rules(cfg.triage.rules), load_decisions(cfg.triage.decisions))


@traced
def select_documents(cfg: AppConfig, sources: list[RawSource]) -> Selection:
    triage = make_triage(cfg)
    pre = triage.pre(sources)
    decisions: dict[str, TriageDecision] = dict(pre.decisions)
    ingestor = factory.make_ingestor(cfg)

    rows: dict[str, dict[str, Any]] = {}
    parsed: dict[str, Document] = {}
    candidates: list[Candidate] = []
    counts = {"ok": 0, "skipped": 0, "failed": 0}
    for source in pre.to_parse:
        t0 = time.perf_counter()
        outcome = ingestor.ingest(source)
        counts[outcome.status] += 1
        row: dict[str, Any] = {
            "path": source.rel_path,
            "sha256": source.sha256,
            "size": source.size,
            "format": outcome.format,
            "parser": outcome.parser,
            "status": outcome.status,
            "reason": outcome.reason,
            "ms": int((time.perf_counter() - t0) * 1000),
        }
        rows[source.rel_path] = row
        if outcome.document is None:
            status = "failed" if outcome.status == "failed" else "skip"
            decisions[source.rel_path] = TriageDecision(
                rel_path=source.rel_path,
                sha256=source.sha256,
                status=status,
                rule="ingest",
                reason=outcome.reason or outcome.status,
            )
            continue
        doc = outcome.document.model_copy(
            update={"meta": {**outcome.document.meta, "size": source.size, "modified_at": source.modified_at}}
        )
        parsed[source.rel_path] = doc
        types: dict[str, int] = {}
        for b in doc.blocks:
            types[b.type.value] = types.get(b.type.value, 0) + 1
        row.update(doc_id=doc.doc_id, title=doc.title, blocks=types, normalizers_removed=outcome.normalizers)
        candidates.append(Candidate(source.rel_path, source.sha256, "\n".join(b.text for b in doc.blocks)))

    post, groups = triage.post(
        [c for c in candidates if c.rel_path not in decisions or decisions[c.rel_path].status == "keep"], pre.stale
    )
    decisions.update(post)

    aliases: dict[str, list[str]] = {}
    for d in decisions.values():
        if d.status == "duplicate":
            aliases.setdefault(d.details["duplicate_of"], []).append(d.rel_path)

    documents: list[Document] = []
    trace: list[dict[str, Any]] = []
    for source in sorted(sources, key=lambda s: s.rel_path):
        d = decisions[source.rel_path]
        row = rows.get(source.rel_path) or {
            "path": source.rel_path,
            "sha256": source.sha256,
            "size": source.size,
            "status": "not_parsed",
            "parser": None,
            "reason": None,
        }
        row.update(triage_status=d.status, triage_rule=d.rule, triage_group=d.group, triage_reason=d.reason)
        trace.append(row)
        if d.status == "keep" and source.rel_path in parsed:
            doc = parsed[source.rel_path]
            meta = {**doc.meta, "triage_rule": d.rule}
            if source.rel_path in aliases:
                meta["aliases"] = sorted(aliases[source.rel_path])
            documents.append(doc.model_copy(update={"meta": meta}))

    grouped = {m for g in groups for m in g.members}
    texts = {c.rel_path: c.text for c in candidates if c.rel_path in grouped}
    ordered = [decisions[s.rel_path] for s in sorted(sources, key=lambda s: s.rel_path)]
    selection = Selection(ordered, documents, trace, counts, groups, texts, pre.stale)
    log.info("triage_done", **selection.counts(), groups=len(groups), stale=len(pre.stale))
    return selection


@dataclass(frozen=True)
class TriageRun:
    triage_id: str
    root: Path
    selection: Selection


def run_triage(cfg: AppConfig, copy_files: bool = True) -> TriageRun:
    """``inverum triage``: отбор без индексации -> var/triage/<triage_id>/."""
    sources = list(factory.make_connector(cfg).list_sources())
    triage_id = stable_hash(
        {
            "dataset": stable_hash([(s.rel_path, s.sha256) for s in sources]),
            "triage": triage_inputs_hash(cfg),
            "config": cfg.build_config_hash(),
            "code": __version__,
        }
    )
    root = cfg.paths.var / "triage" / triage_id
    if root.exists():
        shutil.rmtree(root)  # отчёт вычисляется заново целиком; исходники не трогаются
    selection = select_documents(cfg, sources)
    write_report(
        root,
        decisions=selection.decisions,
        groups=selection.groups,
        sources={s.rel_path: s for s in sources},
        texts=selection.texts,
        stale=selection.stale,
        header={
            "triage_id": triage_id,
            "created_at": utc_now(),
            "root": str(cfg.source.root),
            "rules": str(cfg.triage.rules or "по умолчанию"),
            "decisions": str(cfg.triage.decisions or "нет"),
        },
        templates=cfg.paths.templates / "triage",
        copy_files=copy_files,
    )
    return TriageRun(triage_id, root, selection)
