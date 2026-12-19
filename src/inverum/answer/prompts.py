"""Промпты — файлы-шаблоны Jinja2 с версией в пути; их хэш пишется в трейс (stage2 §4.3)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from inverum.answer.context import Source
from inverum.core.interfaces import Message
from inverum.core.observability import traced
from inverum.core.templates import Templates


class PromptTemplate:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        env = Templates(directory, trim_blocks=False).env
        self._system = env.get_template("system.j2")
        self._user = env.get_template("user.j2")
        digest = hashlib.sha1()
        for name in ("system.j2", "user.j2"):
            digest.update((directory / name).read_bytes())
        self.hash = digest.hexdigest()[:8]
        self.id = f"{directory.parent.name}/{directory.name}@{self.hash}"  # answer/v1@9c1e…

    @traced
    def render_vars(self, **context: object) -> list[Message]:
        """Оба шаблона с одними переменными — для промптов не про ответ (например, аргументы инструментов)."""
        return [
            Message("system", self._system.render(**context).strip()),
            Message("user", self._user.render(**context).strip()),
        ]

    @traced
    def render(self, question: str, sources: list[Source]) -> list[Message]:
        items = [
            {"n": s.n, "citation": s.citation, "text": s.hit.chunk.text, "external": s.hit.chunk.origin == "external"}
            for s in sources
        ]
        return [
            Message("system", self._system.render().strip()),
            Message("user", self._user.render(question=question, sources=items).strip()),
        ]
