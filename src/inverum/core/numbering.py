"""Разметка текста документа: номера пунктов, оглавление, приложения, заголовки КАПСОМ.

Одно определение на весь проект, чтобы все понимали документ одинаково:
- поиск разделов (``ingest.sections``) — какая строка заголовок;
- цитата фрагмента (``chunking.structural``) — какие пункты в нём стоят: «п. 7.3–7.4»;
- оценка (``eval.places``) — где в документе место из подсказки golden dataset.

Правила общие для нормативных документов, без подгонки под отдельный набор: номер «7.3.», «1)», «Раздел 2»,
отточие оглавления, «Приложение № 1». Подгонка под конкретный формат, если понадобится, — отдельным модулем
с выключателем, не здесь.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

N = r"\d{1,2}(?:\.\d{1,2}){0,3}"  # номер пункта: 7, 7.3, 3.6.1
NOISE = r"[\s|„“\"'•·*]*"  # перед номером: граница ячейки «| 5.1.», маркер списка, кавычка — след распознавания скана

# Строка-пункт. После многоуровневого номера (7.3) хватает пробела. После одиночного (7) нужна точка, скобка
# или заглавная: «5 лет …», «2 8» и «16 (шестнадцати) часов» — не пункты. Слово перед номером — «Раздел 2»,
# «Глава 3», «Шаг 1».
NUMBERED_RE = re.compile(
    rf"^{NOISE}(?P<word>(?:раздел|глава|шаг)\s+)?"
    rf"(?P<n>{N})(?P<sep>[.)]|(?<=\.\d)\s|(?<=\.\d\d)\s|\s+(?=(?-i:[А-ЯЁA-Z«])))\s*(?P<rest>.*)",
    re.IGNORECASE,  # для «Раздел»/«раздел»; заглавная после номера проверяется с учётом регистра
)
LEADER_RE = re.compile(r"\.{4,}|…[….]+")  # отточие: строка оглавления «1. Название ........ 5» — не пункт
LEADING_NUMBER_RE = re.compile(rf"^{NOISE}{N}[.)]?\s*")  # номер в начале строки — снять перед сравнением
APPENDIX_RE = re.compile(r"^\s*(?:Приложение|ПРИЛОЖЕНИЕ)\s*(?:№\s*)?(?P<n>\d{1,2}|[А-ЯA-Z])(?![\w.])")
MAX_GROUPS = 3  # больше групп в подписи — только первый и последний пункт: «п. 3.1–4.2»


def letters(text: str) -> str:
    """Только буквы и цифры, нижний регистр, ё как е: для сравнения названий с ошибками распознавания."""
    return re.sub(r"[\W_]+", "", text.lower().replace("ё", "е"))


def is_caps(text: str) -> bool:
    """Набрано КАПСОМ: заглавные буквы, и их хотя бы 4 («4. МАТЕРИАЛЬНАЯ ПОМОЩЬ»)."""
    return text.upper() == text and len(re.findall(r"[А-ЯЁA-Z]", text)) >= 4


def appendix_number(line: str) -> str | None:
    """«Приложение № 1 к Политике» -> «1», «ПРИЛОЖЕНИЕ Б» -> «Б». Слово со строчной («приложение 1 к …»
    в середине фразы) и «Приложения» не считаются."""
    match = APPENDIX_RE.match(line)
    return match["n"].upper() if match else None


def numbered_title(line: str) -> tuple[str, str] | None:
    """Строка «номер + текст» для заголовка: «3. Название» -> («3», «Название»). Тире после номера — след
    распознавания скана: «3. — Название». Строки со словом («Раздел 2») и перечни «1)» сюда не входят."""
    match = NUMBERED_RE.match(line)
    if match is None or match["word"] or match["sep"] == ")":
        return None
    rest = re.sub(r"^[—–-]\s+", "", match["rest"])
    return (match["n"], rest) if rest and (rest[0].isalpha() or rest[0] == "«") else None


def numbered_item(line: str) -> str | None:
    """Номер пункта документа, без перечней: «1)» — элемент списка внутри пункта, а не пункт."""
    match = NUMBERED_RE.match(line)
    return match["n"] if match and match["sep"] != ")" else None


def number_key(number: str) -> tuple[int, ...]:
    """Порядок пунктов: 7.3 < 7.4 < 7.10 < 8."""
    return tuple(int(x) for x in number.split("."))


def inside(number: str, parent: str) -> bool:
    """``number`` — сам ``parent`` или его подпункт: 7.3.1 внутри 7.3, а 7.30 — нет."""
    return number == parent or number.startswith(f"{parent}.")


def items_label(numbers: Sequence[str]) -> str:
    """Подпись пунктов для цитаты: [7.3, 7.3.1, 7.4, 7.5] -> «п. 7.3–7.5»; [5.2, 5.4] -> «п. 5.2, 5.4».

    Подпункт уже названного пункта не пишется. Соседние пункты одного уровня склеиваются в диапазон.
    """
    top: list[str] = []
    for n in numbers:
        if not any(inside(n, t) for t in top):
            top.append(n)
    if not top:
        return ""
    groups: list[list[str]] = [[top[0]]]
    for n in top[1:]:
        prev = groups[-1][-1]
        if number_key(n)[:-1] == number_key(prev)[:-1] and number_key(n)[-1] == number_key(prev)[-1] + 1:
            groups[-1].append(n)
        else:
            groups.append([n])
    if len(groups) > MAX_GROUPS:
        return f"п. {top[0]}–{top[-1]}"
    return "п. " + ", ".join(g[0] if len(g) == 1 else f"{g[0]}–{g[-1]}" for g in groups)
