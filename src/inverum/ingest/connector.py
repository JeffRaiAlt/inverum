"""Коннектор к локальной папке: какие файлы взять и как их идентифицировать."""

from __future__ import annotations

from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path
from typing import Iterator

from inverum.core.hashing import sha256_file
from inverum.core.interfaces import RawSource


def _matches(rel_path: str, pattern: str) -> bool:
    # «**/x» должен совпадать и с файлом в корне, и в подпапках
    if fnmatch(rel_path, pattern):
        return True
    return pattern.startswith("**/") and fnmatch(rel_path.rsplit("/", 1)[-1], pattern[3:])


class FsConnector:
    def __init__(self, root: Path, include: list[str], exclude: list[str], *, skip_links: bool = False) -> None:
        self.root = root
        self.include = include
        self.exclude = exclude
        self.skip_links = skip_links

    def _file(self, path: Path) -> bool:
        # Ссылка внутри подключённой папки может вести к файлу за её пределами.
        return not (self.skip_links and path.is_symlink()) and path.is_file()

    def wanted(self, rel_path: str) -> bool:
        """Берётся ли файл: подходит под ``include`` и не подходит под ``exclude``."""
        return any(_matches(rel_path, p) for p in self.include) and not any(_matches(rel_path, p) for p in self.exclude)

    def count(self, limit: int) -> tuple[int, bool]:
        """Сколько файлов возьмёт коннектор, без чтения содержимого. Просматривается не больше ``limit`` файлов:
        на корне диска полный обход занял бы минуты. Второе значение — обойдена ли папка целиком."""
        found = seen = 0
        for path in self.root.rglob("*"):
            if seen >= limit:
                return found, False
            if self._file(path):
                seen += 1
                found += self.wanted(path.relative_to(self.root).as_posix())
        return found, True

    def list_sources(self) -> Iterator[RawSource]:
        """Файлы в отсортированном порядке: одинаковый вход даёт одинаковый корпус."""
        if not self.root.is_dir():
            raise FileNotFoundError(f"папка источника не найдена: {self.root}")
        paths = sorted(p for p in self.root.rglob("*") if self._file(p))
        for path in paths:
            rel = path.relative_to(self.root).as_posix()
            if not self.wanted(rel):
                continue
            stat = path.stat()
            yield RawSource(
                path=path,
                rel_path=rel,
                sha256=sha256_file(path),
                size=stat.st_size,
                modified_at=datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds"),
            )
