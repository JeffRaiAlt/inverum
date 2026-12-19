"""Отчёт отбора для ручного разбора (docs/triage.md §6).

summary.md, report.csv (UTF-8 с BOM — открывается в Excel), groups.json, decisions_template.toml,
triage_trace.jsonl и review/<группа>/ с КОПИЯМИ файлов. Исходная папка не меняется.
Markdown и TOML оформляются шаблонами из ``templates/triage`` (``paths.templates``), CSV и JSON пишутся здесь.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import textwrap
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from inverum.core.interfaces import RawSource
from inverum.core.models import TriageDecision
from inverum.core.templates import Templates
from inverum.triage.triage import Group

STATUS_RU = {
    "keep": "в индекс",
    "duplicate": "точная копия",
    "skip": "пропущен правилом",
    "quarantine": "карантин",
    "drop": "отброшен вручную",
    "failed": "ошибка разбора",
}


def write_report(
    root: Path,
    decisions: Sequence[TriageDecision],
    groups: Sequence[Group],
    sources: Mapping[str, RawSource],
    texts: Mapping[str, str],
    stale: Sequence[str],
    header: Mapping[str, str],
    templates: Path,
    copy_files: bool = True,
) -> None:
    """Пишет отчёт в ``root``. ``templates`` — каталог шаблонов отбора (``templates/triage``)."""
    tpl = Templates(templates)
    root.mkdir(parents=True, exist_ok=True)
    by_path = {d.rel_path: d for d in decisions}
    _write_csv(root / "report.csv", decisions, sources)
    (root / "groups.json").write_text(
        json.dumps([_group_json(g, by_path, sources) for g in groups], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (root / "triage_trace.jsonl").open("w", encoding="utf-8") as f:
        for d in decisions:
            f.write(d.model_dump_json() + "\n")
    (root / "decisions_template.toml").write_text(
        tpl.render("decisions.toml.j2", **_template_view(decisions, groups, sources)), encoding="utf-8"
    )
    (root / "summary.md").write_text(
        tpl.render("summary.md.j2", **_summary_view(decisions, groups, stale, header, copy_files)), encoding="utf-8"
    )
    if copy_files:
        for g in groups:
            _write_review(tpl, root / "review" / _group_dir(g), g, by_path, sources, texts)


def _write_csv(path: Path, decisions: Sequence[TriageDecision], sources: Mapping[str, RawSource]) -> None:
    cols = ["path", "status", "rule", "group", "name_sim", "content_sim", "size", "modified_at", "reason", "sha256"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")  # «;» — разделитель Excel в русской локали
        w.writerow(cols)
        for d in decisions:
            s = sources[d.rel_path]
            w.writerow(
                [
                    d.rel_path,
                    d.status,
                    d.rule,
                    d.group or "",
                    d.details.get("name_sim", ""),
                    d.details.get("content_sim", ""),
                    s.size,
                    s.modified_at,
                    d.reason,
                    d.sha256,
                ]
            )


def _group_dir(g: Group) -> str:
    slug = re.sub(r"[^\w]+", "-", Path(g.members[0]).stem.lower()).strip("-")[:40] or "group"
    return f"{g.group_id}_{slug}"


def _group_json(g: Group, by_path: Mapping[str, TriageDecision], sources: Mapping[str, RawSource]) -> dict[str, Any]:
    return {
        "group": g.group_id,
        "rule": g.rule,
        "members": [
            {
                "path": m,
                "sha256": sources[m].sha256,
                "size": sources[m].size,
                "modified_at": sources[m].modified_at,
                "status": by_path[m].status,
            }
            for m in g.members
        ],
        "pairs": g.pairs,
    }


def _template_view(
    decisions: Sequence[TriageDecision], groups: Sequence[Group], sources: Mapping[str, RawSource]
) -> dict[str, Any]:
    by_path = {d.rel_path: d for d in decisions}

    def file(m: str) -> dict[str, Any]:
        s = sources[m]
        return {"path": m, "sha256": s.sha256, "modified_at": s.modified_at, "size": _kb(s.size)}

    return {
        "groups": [
            {
                "group_id": g.group_id,
                "rule": g.rule,
                # уже оставленный вручную файл — сразу в keep
                "keep": [file(m) for m in g.members if by_path[m].status == "keep"],
                "drop": [file(m) for m in g.members if by_path[m].status != "keep"],
            }
            for g in groups
        ],
        "loose": [d for d in decisions if d.status == "quarantine" and d.group is None],
    }


def _summary_view(
    decisions: Sequence[TriageDecision],
    groups: Sequence[Group],
    stale: Sequence[str],
    header: Mapping[str, str],
    copy_files: bool,
) -> dict[str, Any]:
    statuses = Counter(d.status for d in decisions)
    rules = Counter((d.rule, d.status) for d in decisions)
    return {
        "triage_id": header.get("triage_id", ""),
        "header": {k: v for k, v in header.items() if k != "triage_id"},
        "statuses": [{"status": s, "title": STATUS_RU[s], "count": statuses.get(s, 0)} for s in STATUS_RU],
        "total": len(decisions),
        "rules": [{"rule": r, "status": s, "count": n} for (r, s), n in sorted(rules.items())],
        # точные копии: копия -> файл, который остался вместо неё (details.duplicate_of)
        "duplicates": sorted(
            (
                {"path": d.rel_path, "original": d.details.get("duplicate_of", "")}
                for d in decisions
                if d.status == "duplicate"
            ),
            key=lambda x: (x["original"], x["path"]),
        ),
        "group_count": len(groups),
        "groups": sorted(groups, key=lambda g: -len(g.members))[:50],
        "copy_files": copy_files,
        "stale": list(stale),
    }


def _write_review(
    templates: Templates,
    folder: Path,
    g: Group,
    by_path: Mapping[str, TriageDecision],
    sources: Mapping[str, RawSource],
    texts: Mapping[str, str],
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for n, m in enumerate(g.members, 1):
        s = sources[m]
        shutil.copy2(s.path, folder / f"{n}__{Path(m).name}")  # копия; оригинал остаётся на месте
        files.append(
            {
                "n": n,
                "path": m,
                "status": by_path[m].status,
                "size": _kb(s.size),
                "modified_at": s.modified_at,
                "copies": sorted(d.rel_path for d in by_path.values() if d.details.get("duplicate_of") == m),
                "snippet": textwrap.shorten(texts.get(m, ""), 400, placeholder=" …"),
            }
        )
    (folder / "group.md").write_text(templates.render("group.md.j2", group=g, files=files), encoding="utf-8")


def _kb(size: int) -> str:
    return f"{max(1, round(size / 1024))} КБ"
