"""Раскладка и чтение/запись артефактов build (artifacts_and_logging §3.3)."""

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from inverum import __version__
from inverum.core.errors import BuildIncomplete, BuildNotFound
from inverum.core.models import Chunk, Document

CORPUS_SCHEMA = "1.0"


@dataclass(frozen=True)
class BuildPaths:
    root: Path

    @property
    def manifest(self) -> Path:
        return self.root / "build_manifest.json"

    @property
    def corpus(self) -> Path:
        return self.root / "corpus"

    @property
    def documents(self) -> Path:
        return self.corpus / "documents.jsonl"

    @property
    def chunks(self) -> Path:
        return self.corpus / "chunks.jsonl"

    @property
    def index(self) -> Path:
        return self.root / "index"

    @property
    def index_manifest(self) -> Path:
        return self.index / "index_manifest.json"

    @property
    def build_id(self) -> str:
        return self.root.name


def write_json(path: Path, data: Any) -> None:
    """Запись через временный файл: незаконченный JSON никогда не окажется на месте настоящего."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(row + "\n")


def read_documents(paths: BuildPaths) -> list[Document]:
    with paths.documents.open(encoding="utf-8") as f:
        return [Document.model_validate_json(line) for line in f if line.strip()]


def read_chunks(paths: BuildPaths) -> list[Chunk]:
    with paths.chunks.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]


def open_build(builds_dir: Path, build_id: str) -> BuildPaths:
    paths = BuildPaths(builds_dir / build_id)
    if not paths.manifest.exists():
        raise BuildNotFound(f"build не найден: {paths.root}")
    status = read_json(paths.manifest).get("status")
    if status != "complete":
        raise BuildIncomplete(f"build {build_id} имеет статус {status!r} и не может использоваться")
    return paths


def environment() -> dict[str, str]:
    return {"python": sys.version.split()[0], "os": platform.platform(), "inverum": __version__}
