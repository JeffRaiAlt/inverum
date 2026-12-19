"""ЭКСПЕРИМЕНТАЛЬНО §4: подсветка совпадений с запросом (``retrieval.highlight``).

Меняет только отображение в ``/search`` и ``inverum search``; на поиск и ответы не влияет.
"""

from __future__ import annotations

from inverum.core.observability import traced
from inverum.index.analyzer import Analyzer

# Служебные слова вопроса: в индексе они нужны (IDF их гасит), а подсвечивать их во фрагменте — шум.
_STOP_WORDS = frozenset(
    "в во на по с со к ко о об от до из за для при про без над под и или а но что как какой какая какое какие "
    "каков каких каким какую кто когда где куда сколько ли же бы не нет да это этот эта эти тот та те то все "
    "весь его ее их он она они мы вы я быть есть был была были будет может можно нужно должен ли чем чего "
    "кого кому каком".split()
)


class Highlighter:
    """Находит во фрагменте места, где совпали термины запроса: та же нормализация, что у BM25."""

    def __init__(self, analyzer: Analyzer, query: str) -> None:
        self._analyzer = analyzer
        stop = {analyzer.stem(w) for w in _STOP_WORDS} | _STOP_WORDS
        self._wanted = {
            t.text for t in analyzer.terms(query) if t.text not in stop and (len(t.text) > 1 or t.text.isdigit())
        }

    def spans(self, text: str) -> list[tuple[int, int]]:
        """Непересекающиеся отрезки ``[start, end)`` по возрастанию."""
        found = sorted((t.start, t.end) for t in self._analyzer.terms(text) if t.text in self._wanted)
        merged: list[tuple[int, int]] = []
        for start, end in found:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    @traced
    def mark(self, text: str, left: str = "**", right: str = "**") -> str:
        """Текст с выделенными совпадениями — для консоли."""
        out, pos = [], 0
        for start, end in self.spans(text):
            out += [text[pos:start], left, text[start:end], right]
            pos = end
        out.append(text[pos:])
        return "".join(out)
