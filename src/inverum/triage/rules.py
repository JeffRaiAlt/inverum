"""Файл правил и файл ручных решений (docs/triage.md §4.4, §5): toml -> pydantic со строгой проверкой.

Набор типов правил фиксирован; неизвестный тип, лишний ключ или недопустимое действие — ошибка с указанием места.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from inverum.core.errors import ConfigError

PHASE1 = ("filename_pattern", "exact_duplicate", "file_size")
PHASE2 = ("too_little_text", "similar_group")

# Служебные хвосты в именах файлов. Строка — литерал (ищется как отдельное слово),
# "re:<выражение>" — регулярное выражение. Номера и даты не удаляются: они отличают разные документы.
DEFAULT_NAME_NOISE = [
    "копия",
    "copy",
    "final",
    "финал",
    "финальная",
    "новый",
    "новая",
    "new",
    "исправленный",
    "исправленная",
    "re:\\(\\d+\\)",
    "re:\\bv\\d+\\b",
    "re:\\b(ред|редакция|версия|вер)\\b\\.?\\s*[\\d.]*",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Rule(_Strict):
    id: str = Field(min_length=1)
    enabled: bool = True


class FilenamePatternRule(_Rule):
    type: Literal["filename_pattern"]
    patterns: list[str] = Field(min_length=1)  # glob; с «/» — по пути, иначе по имени файла; без учёта регистра
    action: Literal["skip", "quarantine"] = "skip"


class ExactDuplicateRule(_Rule):
    type: Literal["exact_duplicate"]
    action: Literal["keep_one"] = "keep_one"


class FileSizeRule(_Rule):
    type: Literal["file_size"]
    min_bytes: int = Field(default=0, ge=0)
    max_bytes: int | None = Field(default=None, gt=0)
    action: Literal["skip"] = "skip"


class TooLittleTextRule(_Rule):
    type: Literal["too_little_text"]
    min_chars: int = Field(gt=0)
    action: Literal["skip"] = "skip"


class SimilarGroupRule(_Rule):
    type: Literal["similar_group"]
    mode: Literal["both", "name", "content"] = "both"
    name_similarity: float = Field(default=0.9, ge=0, le=1)
    content_similarity: float = Field(default=0.6, ge=0, le=1)
    action: Literal["quarantine"] = "quarantine"


Rule = Annotated[
    FilenamePatternRule | ExactDuplicateRule | FileSizeRule | TooLittleTextRule | SimilarGroupRule,
    Field(discriminator="type"),
]

DEFAULT_RULES: list[dict[str, Any]] = [
    {"id": "temp-files", "type": "filename_pattern", "patterns": ["~$*", "*.tmp"], "action": "skip"},
    {"id": "exact-copies", "type": "exact_duplicate", "action": "keep_one"},
]


class TriageRules(_Strict):
    version: Literal[1] = 1
    name_noise: list[str] = DEFAULT_NAME_NOISE
    rule: list[Rule] = []

    @model_validator(mode="after")
    def _unique_ids(self) -> TriageRules:
        ids = [r.id for r in self.rule]
        dups = sorted({i for i in ids if ids.count(i) > 1})
        if dups:
            raise ValueError(f"повторяющиеся id правил: {dups}")
        return self

    def active(self, phase: tuple[str, ...]) -> list[Any]:
        return [r for r in self.rule if r.enabled and r.type in phase]


class FileRef(_Strict):
    path: str = Field(min_length=1)  # путь относительно корня источника, через «/»
    sha256: str = Field(min_length=8)

    @field_validator("path")
    @classmethod
    def _posix(cls, v: str) -> str:
        return v.replace("\\", "/")


class GroupDecision(_Strict):
    keep: list[FileRef] = []
    drop: list[FileRef] = []
    note: str = ""

    @field_validator("keep", mode="before")
    @classmethod
    def _one_or_many(cls, v: Any) -> Any:
        return [v] if isinstance(v, dict) else v


class SeparateDecision(_Strict):
    files: list[FileRef] = Field(min_length=2)
    note: str = ""


class FileDecision(FileRef):
    status: Literal["keep", "drop"]
    note: str = ""


class TriageDecisions(_Strict):
    version: Literal[1] = 1
    group: list[GroupDecision] = []
    separate: list[SeparateDecision] = []
    file: list[FileDecision] = []

    def forced(self) -> dict[str, tuple[str, str, str]]:
        """path -> (status, sha256, note) из [[group]] и [[file]]; при противоречии — ошибка."""
        out: dict[str, tuple[str, str, str]] = {}

        def put(ref: FileRef, status: str, note: str) -> None:
            prev = out.get(ref.path)
            if prev and prev[0] != status:
                raise ConfigError(f"ручные решения противоречат друг другу для {ref.path!r}: {prev[0]} и {status}")
            out[ref.path] = (status, ref.sha256, note)

        for g in self.group:
            for ref in g.keep:
                put(ref, "keep", g.note)
            for ref in g.drop:
                put(ref, "drop", g.note)
        for f in self.file:
            put(f, f.status, f.note)
        return out


def _load(path: Path, model: type[BaseModel], what: str) -> Any:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: ошибка синтаксиса toml: {e}") from None
    try:
        return model.model_validate(data)
    except ValidationError as e:
        lines = [f"  {'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]
        raise ConfigError(f"{path}: ошибки в файле {what}:\n" + "\n".join(lines)) from None


def load_rules(path: Path | None) -> TriageRules:
    if path is None or not path.exists():
        return TriageRules.model_validate({"rule": DEFAULT_RULES})
    return _load(path, TriageRules, "правил отбора")


def load_decisions(path: Path | None) -> TriageDecisions:
    if path is None or not path.exists():
        return TriageDecisions()
    return _load(path, TriageDecisions, "ручных решений")
