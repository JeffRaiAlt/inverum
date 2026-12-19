"""Реестр реализаций: имя из конфига -> конструктор. Обычный словарь, без entry points."""

from __future__ import annotations

from typing import Callable, Generic, TypeVar

from inverum.core.errors import ConfigError

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Callable[..., T]] = {}

    def register(self, name: str, factory: Callable[..., T]) -> None:
        if name in self._items:
            raise ValueError(f"{self.kind} '{name}' уже зарегистрирован")
        self._items[name] = factory

    def create(self, name: str, **kwargs: object) -> T:
        try:
            factory = self._items[name]
        except KeyError:
            known = ", ".join(sorted(self._items)) or "—"
            raise ConfigError(f"неизвестный {self.kind} '{name}'; доступны: {known}") from None
        return factory(**kwargs)

    def names(self) -> list[str]:
        return sorted(self._items)
