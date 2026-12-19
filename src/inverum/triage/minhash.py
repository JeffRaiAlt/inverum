"""Сходство содержимого документов: коэффициент Жаккара по словесным шинглам. MinHash и LSH — datasketch.

1. Текст -> шинглы: все последовательности из 5 слов подряд (``shingles``).
2. Шинглы -> сигнатура MinHash из 128 значений (Broder, 1997).
3. ``MinHashLSH`` раскладывает сигнатуры по корзинам, и сравниваются только пары из общих корзин:
   без матрицы n×n, которая на тысячах документов не помещается в память.
4. Решение по паре-кандидату — точный Жаккар по множествам шинглов. Оценка по сигнатурам ошибается
   примерно на ±0,05, и у порога решала бы случайность перестановок; точный счёт нужен только
   кандидатам, поэтому недорог.

Пустой текст (ни одного слова) сигнатуры не получает и ни с чем не похож. В datasketch две пустые
сигнатуры дают сходство 1,0, и документы без текста (сканы без текстового слоя) склеились бы в группу.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from datasketch import LeanMinHash, MinHash, MinHashLSH

from inverum.core.observability import get_logger, traced

log = get_logger(__name__)

NUM_PERM = 128
SHINGLE_SIZE = 5
SEED = 42
# Допустимая вероятность, что LSH не предложит пару со сходством ровно на пороге. Чем выше сходство,
# тем она меньше. Ложных кандидатов отсекает точный Жаккар, поэтому полнота важнее их числа.
MAX_MISS = 1e-3

_WORD = re.compile(r"\w+", re.UNICODE)

Signature = LeanMinHash | None  # None — пустой текст


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("ё", "е"))


def shingles(text: str, size: int = SHINGLE_SIZE) -> set[str]:
    tokens = words(text)
    if len(tokens) < size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


@traced
def signatures(texts: Iterable[str], num_perm: int = NUM_PERM, seed: int = SEED) -> list[Signature]:
    """Сигнатура MinHash для каждого текста; ``None`` — в тексте нет слов."""
    out: list[Signature] = []
    for text in texts:
        items = shingles(text)
        if not items:
            out.append(None)
            continue
        m = MinHash(num_perm=num_perm, seed=seed)
        m.update_batch([s.encode("utf-8") for s in items])
        out.append(LeanMinHash(m))
    return out


def jaccard(a: set[str], b: set[str]) -> float:
    """Точный коэффициент Жаккара; если одно из множеств пустое — 0."""
    return len(a & b) / len(a | b) if a and b else 0.0


def jaccard_exact(a: str, b: str, size: int = SHINGLE_SIZE) -> float:
    return jaccard(shingles(a, size), shingles(b, size))


def bands(threshold: float, num_perm: int = NUM_PERM, max_miss: float = MAX_MISS) -> tuple[int, int]:
    """Параметры LSH ``(b, r)``: ``b`` полос по ``r`` значений сигнатуры.

    Пара со сходством ``s`` становится кандидатом с вероятностью ``1 - (1 - s**r) ** b``. Берётся самое
    длинное ``r`` (меньше лишних кандидатов), при котором пропуск пары на пороге не больше ``max_miss``.
    Подбор по умолчанию в datasketch уравновешивает пропуски и лишних кандидатов: при пороге 0,6 он
    пропускает около 13 % пар на самом пороге."""
    for r in range(num_perm, 0, -1):
        b = num_perm // r
        if (1 - threshold**r) ** b <= max_miss:
            return b, r
    return num_perm, 1


class ContentSimilarity:
    """Сходство содержимого набора текстов: кандидаты — LSH по сигнатурам, решение — точный Жаккар.

    Номера ``i``, ``j`` — позиции текстов в переданном списке. Шинглы считаются при первом обращении
    к тексту и хранятся до конца работы объекта: точный счёт нужен только кандидатам."""

    def __init__(self, texts: Sequence[str]) -> None:
        self._texts = list(texts)
        self._shingles: dict[int, set[str]] = {}
        self.signatures = signatures(self._texts)

    def jaccard(self, i: int, j: int) -> float:
        return jaccard(self._of(i), self._of(j))

    @traced(result=False)
    def pairs(self, threshold: float) -> dict[tuple[int, int], float]:
        """Пары ``(i, j)``, ``i < j``, с точным Жаккаром ≥ ``threshold``. Пустые тексты не участвуют."""
        sigs = self.signatures
        present = [i for i, s in enumerate(sigs) if s is not None]
        if len(present) < 2:
            return {}
        if threshold <= 0:  # похожи все: LSH не нужен
            candidates = [(i, j) for k, i in enumerate(present) for j in present[k + 1 :]]
        else:
            lsh = MinHashLSH(threshold=min(threshold, 0.99), num_perm=NUM_PERM, params=bands(threshold))
            for i in present:
                lsh.insert(i, sigs[i])
            candidates = sorted({(i, j) for i in present for j in lsh.query(sigs[i]) if j > i})
        scores = {pair: self.jaccard(*pair) for pair in candidates}
        log.debug("content_pairs", texts=len(sigs), candidates=len(candidates), threshold=threshold,
                  bands=bands(threshold) if threshold > 0 else None)  # fmt: skip
        return {pair: s for pair, s in scores.items() if s >= threshold}

    def _of(self, i: int) -> set[str]:
        if i not in self._shingles:
            self._shingles[i] = shingles(self._texts[i])
        return self._shingles[i]
