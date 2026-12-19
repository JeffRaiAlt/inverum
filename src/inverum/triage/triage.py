"""Движок отбора (docs/triage.md §2–5).

Фаза 1 (до разбора) — ручные решения и дешёвые правила по пути, размеру и sha256.
Фаза 2 (после разбора) — правила по тексту: мало текста, группы похожих документов.
Решения — функция входов: порядок обхода файлов на результат не влияет.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from inverum.core.interfaces import RawSource
from inverum.core.models import TriageDecision
from inverum.core.observability import get_logger, traced
from inverum.triage.minhash import ContentSimilarity
from inverum.triage.names import NameNormalizer, name_similarity_matrix
from inverum.triage.rules import (
    PHASE1,
    PHASE2,
    ExactDuplicateRule,
    FilenamePatternRule,
    FileSizeRule,
    SimilarGroupRule,
    TooLittleTextRule,
    TriageDecisions,
    TriageRules,
)

log = get_logger(__name__)


@dataclass(frozen=True)
class Candidate:
    """Разобранный файл для фазы 2."""

    rel_path: str
    sha256: str
    text: str


@dataclass
class Group:
    group_id: str
    rule: str
    members: list[str]  # rel_path, отсортированы
    pairs: list[dict[str, Any]] = field(default_factory=list)  # a, b, name_sim, content_sim


@dataclass
class PreResult:
    decisions: dict[str, TriageDecision]  # уже решённые файлы (не разбираются, кроме manual keep)
    to_parse: list[RawSource]  # нерешённые + оставленные вручную (они — «якоря» для групп)
    stale: list[str]  # ручные решения, файл которых изменился


class Triage:
    def __init__(self, rules: TriageRules, decisions: TriageDecisions | None = None) -> None:
        self.rules = rules
        self.decisions = decisions or TriageDecisions()
        self.normalize_name = NameNormalizer(rules.name_noise)
        self._forced = self.decisions.forced()
        self._separate = [{f.path for f in s.files} for s in self.decisions.separate]
        self._manual_keep: set[str] = set()

    # ---------- фаза 1 ----------

    @traced
    def pre(self, sources: Sequence[RawSource]) -> PreResult:
        sources = sorted(sources, key=lambda s: s.rel_path)
        decided: dict[str, TriageDecision] = {}
        stale: list[str] = []
        self._manual_keep = set()

        for s in sources:
            forced = self._forced.get(s.rel_path)
            if forced is None:
                continue
            status, sha, note = forced
            if sha != s.sha256:
                stale.append(s.rel_path)  # файл изменился — решение устарело, файл снова проходит правила
                continue
            decided[s.rel_path] = _decision(s, status, "manual", note or f"ручное решение: {status}")
            if status == "keep":
                self._manual_keep.add(s.rel_path)

        def open_() -> list[RawSource]:
            return [s for s in sources if s.rel_path not in decided]

        for rule in self.rules.active(PHASE1):
            if isinstance(rule, FilenamePatternRule):
                for s in open_():
                    pattern = _match(s.rel_path, rule.patterns)
                    if pattern:
                        decided[s.rel_path] = _decision(s, rule.action, rule.id, f"имя подходит под {pattern!r}")
            elif isinstance(rule, FileSizeRule):
                for s in open_():
                    too_big = rule.max_bytes is not None and s.size > rule.max_bytes
                    if s.size < rule.min_bytes or too_big:
                        decided[s.rel_path] = _decision(s, rule.action, rule.id, f"размер {s.size} байт вне границ")
            elif isinstance(rule, ExactDuplicateRule):
                manual = {p for p, d in decided.items() if d.rule == "manual"}
                by_sha: dict[str, list[RawSource]] = {}
                for s in sources:
                    if s.rel_path not in decided or s.rel_path in manual:
                        by_sha.setdefault(s.sha256, []).append(s)
                for same in by_sha.values():
                    if len(same) < 2:
                        continue
                    kept = [s for s in same if s.rel_path in self._manual_keep]
                    dropped = [s for s in same if s.rel_path in manual and not kept]
                    if dropped:  # копия файла, отброшенного вручную, отбрасывается вместе с ним
                        for s in same:
                            if s.rel_path not in decided:
                                decided[s.rel_path] = _decision(
                                    s, "drop", rule.id, f"точная копия отброшенного вручную {dropped[0].rel_path}"
                                )
                        continue
                    primary = min(kept or same, key=_primary_key)
                    for s in same:
                        if s is not primary and s.rel_path not in decided:
                            decided[s.rel_path] = _decision(
                                s,
                                "duplicate",
                                rule.id,
                                f"точная копия {primary.rel_path}",
                                details={"duplicate_of": primary.rel_path},
                            )

        for path in stale:
            d = decided.get(path)
            if d is not None:
                decided[path] = d.model_copy(update={"details": {**d.details, "decision_stale": True}})
        to_parse = [s for s in sources if s.rel_path not in decided or s.rel_path in self._manual_keep]
        return PreResult(decided, to_parse, stale)

    # ---------- фаза 2 ----------

    @traced
    def post(
        self, candidates: Sequence[Candidate], stale: Sequence[str] = ()
    ) -> tuple[dict[str, TriageDecision], list[Group]]:
        """Решения для разобранных файлов (кроме оставленных вручную — у них уже есть решение)."""
        cands = sorted(candidates, key=lambda c: c.rel_path)
        by_path = {c.rel_path: c for c in cands}
        decided: dict[str, TriageDecision] = {}
        raw_groups: list[tuple[str, list[str], list[dict[str, Any]]]] = []

        def open_() -> list[Candidate]:
            return [c for c in cands if c.rel_path not in decided and c.rel_path not in self._manual_keep]

        for rule in self.rules.active(PHASE2):
            if isinstance(rule, TooLittleTextRule):
                for c in open_():
                    n = len(c.text.strip())
                    if n < rule.min_chars:
                        decided[c.rel_path] = _cdecision(
                            c, rule.action, rule.id, f"текста {n} символов < {rule.min_chars}"
                        )
            elif isinstance(rule, SimilarGroupRule):
                pool = open_() + [by_path[p] for p in sorted(self._manual_keep) if p in by_path]
                for members, pairs in self._groups(rule, pool):
                    if any(m not in self._manual_keep for m in members):
                        raw_groups.append((rule.id, members, pairs))
                        for m in members:
                            if m not in self._manual_keep:
                                decided[m] = _cdecision(by_path[m], "quarantine", rule.id, "")

        groups: list[Group] = []
        for n, (rule_id, members, pairs) in enumerate(sorted(raw_groups, key=lambda g: (g[1], g[0])), 1):
            gid = f"G{n:04d}"
            groups.append(Group(gid, rule_id, members, pairs))
            for m in members:
                if m in self._manual_keep:
                    continue
                best = _best_pair(m, pairs)
                decided[m] = decided[m].model_copy(
                    update={
                        "group": gid,
                        "reason": f"похож на {best['other']} (название {best['name_sim']:.2f}, "
                        f"содержимое {best['content_sim']:.2f}); ждёт ручного решения",
                        "details": {"name_sim": best["name_sim"], "content_sim": best["content_sim"]},
                    }
                )

        for c in cands:
            if c.rel_path not in decided and c.rel_path not in self._manual_keep:
                decided[c.rel_path] = _cdecision(c, "keep", "default", "правила не сработали")
        for path in stale:
            if path in decided:
                d = decided[path]
                decided[path] = d.model_copy(update={"details": {**d.details, "decision_stale": True}})
        return decided, groups

    def _groups(self, rule: SimilarGroupRule, pool: list[Candidate]) -> list[tuple[list[str], list[dict[str, Any]]]]:
        if len(pool) < 2:
            return []
        pool = sorted(pool, key=lambda c: c.rel_path)
        paths = [c.rel_path for c in pool]
        names = name_similarity_matrix([self.normalize_name(p) for p in paths])
        content = ContentSimilarity([c.text for c in pool])
        if rule.mode == "name":
            edges = [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(names >= rule.name_similarity, k=1)))]
        else:  # content, both: кандидаты LSH с точным Жаккаром не ниже порога; both — и похожее имя
            similar = content.pairs(rule.content_similarity)
            edges = sorted(p for p in similar if rule.mode == "content" or names[p] >= rule.name_similarity)

        parent = list(range(len(pool)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        anchors = {i for i, p in enumerate(paths) if p in self._manual_keep}
        for i, j in edges:
            if (i in anchors and j in anchors) or self._separated(paths[i], paths[j]):
                continue
            parent[find(i)] = find(j)

        comps: dict[int, list[int]] = {}
        for i in range(len(pool)):
            comps.setdefault(find(i), []).append(i)
        out = []
        for idx in comps.values():
            if len(idx) < 2:
                continue
            pairs = [
                {
                    "a": paths[i],
                    "b": paths[j],
                    "name_sim": round(float(names[i, j]), 3),
                    "content_sim": round(content.jaccard(i, j), 3),
                }
                for k, i in enumerate(idx)
                for j in idx[k + 1 :]
            ]
            out.append(([paths[i] for i in idx], pairs))
        return out

    def _separated(self, a: str, b: str) -> bool:
        return any(a in s and b in s for s in self._separate)


def _primary_key(s: RawSource) -> tuple[int, int, str]:
    """Основной из точных копий: ближе к корню, короче путь, затем по алфавиту («Архив/… (копия)» проиграет)."""
    return s.rel_path.count("/"), len(s.rel_path), s.rel_path


def _match(rel_path: str, patterns: list[str]) -> str | None:
    name = rel_path.rsplit("/", 1)[-1].casefold()
    for p in patterns:
        target = rel_path.casefold() if "/" in p else name
        if fnmatch.fnmatchcase(target, p.casefold()):
            return p
    return None


def _decision(s: RawSource, status: str, rule: str, reason: str, details: dict | None = None) -> TriageDecision:
    return TriageDecision(
        rel_path=s.rel_path, sha256=s.sha256, status=status, rule=rule, reason=reason, details=details or {}
    )


def _cdecision(c: Candidate, status: str, rule: str, reason: str) -> TriageDecision:
    return TriageDecision(rel_path=c.rel_path, sha256=c.sha256, status=status, rule=rule, reason=reason)


def _best_pair(member: str, pairs: list[dict[str, Any]]) -> dict[str, Any]:
    mine = [p for p in pairs if member in (p["a"], p["b"])]
    best = max(mine, key=lambda p: (p["content_sim"], p["name_sim"]))
    return {**best, "other": best["b"] if best["a"] == member else best["a"]}
