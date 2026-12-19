"""Карточка статьи Википедии (инфобокс) из вики-разметки: ``[("вступил в силу", "26 января 2007 года"), …]``.

В обычный текст статьи карточка не попадает, а даты, лицензии и номера часто есть только в ней.
Разбор упрощённый: значения, которые шаблон сам берёт из Викиданных, в разметке отсутствуют и не видны.
"""

from __future__ import annotations

import re

MIN_FIELDS = 3  # у служебных шаблонов («Не хватает источников|дата=…») полей меньше
MAX_VALUE = 300

_DROP_RE = re.compile(r"<!--.*?-->|<ref[^>]*/>|<ref.*?</ref>", re.DOTALL | re.IGNORECASE)
_TEMPLATE_RE = re.compile(r"\{\{([^{}]*)\}\}")  # самый вложенный шаблон
_FILE_RE = re.compile(r"\[\[(?:Файл|File|Изображение|Image):[^\[\]]*\]\]", re.IGNORECASE)
_LINK_RE = re.compile(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]")
_URL_RE = re.compile(r"\[https?://\S+\s*([^\]]*)\]")
_DECOR_RE = re.compile(r"изображ|логотип|скриншот|подпись|ширина|размер|цвет|викисклад|викитека", re.IGNORECASE)
_IMAGE_RE = re.compile(r"\.(?:svg|png|jpe?g|gif)\b", re.IGNORECASE)


def parse_infobox(wikitext: str) -> list[tuple[str, str]]:
    cards = [_fields(t) for t in _top_templates(_DROP_RE.sub("", wikitext))]
    return next((card for card in cards if len(card) >= MIN_FIELDS), [])


def _top_templates(text: str) -> list[str]:
    """Содержимое шаблонов верхнего уровня; незакрытый шаблон пропускается."""
    out, depth, start = [], 0, 0
    for m in re.finditer(r"\{\{|\}\}", text):
        if m[0] == "{{":
            if depth == 0:
                start = m.end()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                out.append(text[start : m.start()])
    return out


def _fields(template: str) -> list[tuple[str, str]]:
    fields = []
    for part in _split(template)[1:]:
        name, sep, raw = part.partition("=")
        name, value = name.strip(), _plain(raw)
        if sep and name and value and len(value) <= MAX_VALUE and not _DECOR_RE.search(name):
            if not _IMAGE_RE.search(value):
                fields.append((name, value))
    return fields


def _split(template: str) -> list[str]:
    """Делит по ``|``, кроме тех, что внутри вложенных шаблонов и ссылок."""
    parts, depth, start = [], 0, 0
    for m in re.finditer(r"\{\{|\[\[|\}\}|\]\]|\|", template):
        if m[0] in ("{{", "[["):
            depth += 1
        elif m[0] != "|":
            depth -= 1
        elif depth == 0:
            parts.append(template[start : m.start()])
            start = m.end()
    return [*parts, template[start:]]


def _plain(value: str) -> str:
    value = _LINK_RE.sub(r"\1", _FILE_RE.sub("", value))
    while _TEMPLATE_RE.search(value):
        value = _TEMPLATE_RE.sub(_expand, value)
    value = re.sub(r"<br\s*/?>|\n\s*\*", ", ", _URL_RE.sub(r"\1", value), flags=re.IGNORECASE)
    value = re.sub(r"<[^>]+>|'{2,}", "", value).replace("&nbsp;", " ")
    return " ".join(value.split()).strip(" ,*")


def _expand(match: re.Match[str]) -> str:
    """``{{дата|27|07|2006|1}}`` -> «27.07.2006», ``{{nobr|текст}}`` -> «текст»."""
    args = [a.strip() for a in match[1].split("|")[1:] if a.strip() and "=" not in a]
    if len(args) >= 3 and all(a.isdigit() for a in args[:3]):
        return ".".join(args[:3])
    return " ".join(args)
