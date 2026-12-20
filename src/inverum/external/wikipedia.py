"""Инструмент «Википедия» (реализация ``ExternalTool``): статьи по терминам из вопроса.

``plan``: термины находит ``TermExtractor`` (правила); наружу уходят только они — ``{"queries": [...]}``.
``call``: MediaWiki Action API. На каждый запрос — статья с таким названием, а если её нет или это список
значений — лучшая из поиска. Статья режется тем же чанкером, что и документы; фрагменты потом отбирает
reranker (``rerank = True``). Сбой возвращается статусом, а не исключением.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx

from inverum.core.interfaces import Chunker, ExternalResult, Route, ToolPlan, function_schema
from inverum.core.models import Block, BlockType, Chunk, Document, ScoredChunk
from inverum.core.observability import get_logger, traced
from inverum.external.infobox import parse_infobox
from inverum.external.terms import TermExtractor
from inverum.external.tool_args import GROUNDING

log = get_logger(__name__)

_HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1$")
_SKIP_SECTIONS = {"примечания", "литература", "ссылки", "см. также", "источники"}
_PAGE = {
    "prop": "extracts|revisions|pageprops",
    "explaintext": 1,
    "exsectionformat": "wiki",
    "rvprop": "ids|timestamp|content",  # разметка вступления — ради карточки статьи
    "rvslots": "main",
    "rvsection": 0,
    "ppprop": "disambiguation",
    "redirects": 1,
}


class _DeadlineExceeded(Exception):
    pass


class _ApiError(Exception):
    """MediaWiki ответил 200, но с полем error (ratelimited, maxlag…): это сбой источника, а не «не найдено»."""


class WikipediaTool:
    name = "wikipedia"
    rerank = True  # статья целиком в контекст не идёт: фрагменты отбирает reranker

    def __init__(
        self,
        extractor: TermExtractor,
        chunker: Chunker,
        base_url: str = "https://ru.wikipedia.org/w/api.php",
        timeout_s: float = 5,
        contact: str | None = None,
        contact_env: str = "",
        max_pages: int = 2,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.extractor = extractor
        self.base_url = base_url
        self.chunker = chunker
        self.timeout_s = timeout_s  # на всё обращение целиком, а не на один HTTP-запрос
        self.max_pages = max_pages
        self.has_contact = bool(contact)
        self.contact_env = contact_env  # для подсказки при 403: какую переменную задать
        agent = f"inverum/0.1 ({contact})" if contact else "inverum/0.1"
        self._http = httpx.Client(headers={"User-Agent": f"{agent} python-httpx/{httpx.__version__}"},
                                  transport=transport)  # fmt: skip
        self._lock = threading.Lock()  # правила Википедии: не больше одного запроса одновременно

    # ---------- аргументы ----------

    @traced
    def plan(self, question: str, hits: Sequence[ScoredChunk]) -> ToolPlan:
        queries = self.extractor.extract(question, hits)
        if not queries:
            return ToolPlan(None, "в вопросе нет терминов для внешнего запроса")
        return ToolPlan({"queries": queries})

    # ---------- вызов ----------

    @traced
    def call(self, args: Mapping[str, Any]) -> ExternalResult:
        queries: Sequence[str] = args["queries"]
        deadline = time.monotonic() + self.timeout_s
        pages: dict[int, dict[str, Any]] = {}
        try:
            if not self._lock.acquire(timeout=self.timeout_s):
                raise _DeadlineExceeded
            try:
                for query in queries:
                    if len(pages) < self.max_pages and (page := self._find(query, deadline)):
                        pages.setdefault(page["pageid"], page)
            finally:
                self._lock.release()
        except (httpx.TimeoutException, _DeadlineExceeded):
            failure = ("timeout", f"нет ответа за {self.timeout_s:g} с")
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            hint = (
                f"; задайте контакт в переменной окружения {self.contact_env or '(external.wikipedia.contact_env)'}"
                if code == 403 and not self.has_contact
                else ""
            )
            failure = ("unavailable" if code >= 500 else "error", f"HTTP {code}{hint}")
        except httpx.TransportError as e:
            failure = ("unavailable", type(e).__name__)
        except _ApiError as e:
            failure = ("error", f"MediaWiki: {e}")
        except Exception as e:  # не JSON, неожиданная схема ответа
            failure = ("error", f"{type(e).__name__}: {e}")
        else:
            chunks = [c for page in pages.values() for c in self._chunks(page)]
            return ExternalResult("ok", chunks, None if chunks else "статья не найдена")
        log.warning("external_failed", tool=self.name, status=failure[0], detail=failure[1])
        return ExternalResult(failure[0], [], failure[1])  # type: ignore[arg-type]

    # ---------- MediaWiki API ----------

    @traced
    def _find(self, query: str, deadline: float) -> dict[str, Any] | None:
        page = self._page(query, deadline)
        if page is not None:
            return page
        found = self._get(deadline, list="search", srsearch=query, srlimit=2, srprop="").get("search", [])
        return next((p for hit in found if (p := self._page(hit["title"], deadline))), None)

    @traced
    def _page(self, title: str, deadline: float) -> dict[str, Any] | None:
        """Статья по названию; ``None`` — нет такой, пустая или список значений."""
        pages = self._get(deadline, titles=title.replace("|", " "), **_PAGE).get("pages", [])
        page = pages[0] if pages else {}
        usable = page.get("extract") and "disambiguation" not in page.get("pageprops", {})
        return page if usable else None

    @traced
    def _get(self, deadline: float, **params: Any) -> dict[str, Any]:
        left = deadline - time.monotonic()
        if left <= 0:
            raise _DeadlineExceeded
        params = {"action": "query", "format": "json", "formatversion": 2, **params}
        response = self._http.get(self.base_url, params=params, timeout=left)
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            error = data["error"]
            raise _ApiError(f"{error.get('code', '?')}: {error.get('info', '')}"[:200])
        if "query" not in data:  # ответ без результата (бывает и без ошибки): считаем, что ничего не найдено
            log.warning("wikipedia_no_query", params=sorted(params), body=response.text[:300])
            return {}
        return data["query"]

    # ---------- статья -> фрагменты ----------

    def _chunks(self, page: dict[str, Any]) -> list[Chunk]:
        return [c.model_copy(update={"origin": "external"}) for c in self.chunker.chunk(self._document(page))]

    @staticmethod
    def _block(n: int, text: str, path: list[str]) -> Block:
        return Block(block_id=f"b{n:04d}", type=BlockType.PARAGRAPH, text=text, section_path=path)

    def _infobox(self, page: dict[str, Any]) -> list[tuple[str, str]]:
        """Карточка — дополнение: если её не разобрать, остаётся текст статьи."""
        try:
            return parse_infobox(page["revisions"][0]["slots"]["main"]["content"])
        except Exception as e:
            log.warning("infobox_skipped", page=page.get("title"), error=f"{type(e).__name__}: {e}")
            return []

    def _document(self, page: dict[str, Any]) -> Document:
        revision = page["revisions"][0]
        lines = [line for raw in page["extract"].splitlines() if (line := raw.strip())]
        lead = next((i for i, line in enumerate(lines) if _HEADING_RE.match(line)), len(lines))
        blocks = [self._block(i, line, []) for i, line in enumerate(lines[:lead])]
        # карточка — отдельный раздел сразу после вступления: она одна из первых попадает к reranker-у
        for name, value in self._infobox(page):
            blocks.append(self._block(len(blocks), f"{name}: {value}", ["Карточка статьи"]))
        path: list[tuple[int, str]] = []
        for line in lines[lead:]:
            heading = _HEADING_RE.match(line)
            if heading:
                level = len(heading[1])
                path = [p for p in path if p[0] < level] + [(level, heading[2])]
            elif not any(title.lower() in _SKIP_SECTIONS for _, title in path):
                blocks.append(self._block(len(blocks), line, [title for _, title in path]))
        # ссылка на ревизию: статья может измениться, процитированный текст — нет
        url = httpx.URL(self.base_url).copy_with(path="/w/index.php", query=f"oldid={revision['revid']}".encode())
        return Document(
            doc_id=f"wikipedia:{page['pageid']}",
            source_path=str(url),
            sha256=hashlib.sha256(page["extract"].encode()).hexdigest(),
            title=f"Википедия: {page['title']} (ред. от {revision['timestamp'][:10]})",
            blocks=blocks,
        )


# запрос модели уходит, только если в нём осталась хотя бы половина значимых слов: модель дописала дату —
# обрезаем; модель подменила вопрос своим запросом («трудовой кодекс РФ отпуск» -> «отпуск») — нет
MIN_KEPT = 0.5


def langchain_route(tool: WikipediaTool, tokenize: Callable[[str], list[str]]) -> Route:
    """Википедия для модели. Запросы модели проходят ту же защиту, что термины правил: из запроса убираются слова
    (по основе — ``tokenize`` анализатора BM25), которых нет в вопросе после маскировки почты, ФИО, организаций
    и ``denylist``. Запросов не больше ``max_queries``."""
    extractor = tool.extractor

    def trim(query: str, allowed: set[str]) -> str:
        """Запрос без слов, которых нет в вопросе: модель любит дописывать известное ей сама —
        «Федеральный закон от 27.07.2006 № 152-ФЗ» -> «Федеральный закон № 152-ФЗ». Знаки без основ («№», «—»)
        внутри остаются, по краям — нет. Из вопроса меньше ``MIN_KEPT`` слов — пусто: это уже не запрос из вопроса."""
        words = [w for w in query.split() if tokenize(w)]  # значимые: знаки «№», «—» не в счёт
        kept = [w for w in query.split() if set(tokenize(w)) <= allowed]
        if not words or sum(1 for w in kept if tokenize(w)) < MIN_KEPT * len(words):
            return ""
        while kept and not tokenize(kept[0]):
            kept.pop(0)
        while kept and not tokenize(kept[-1]):
            kept.pop()
        return " ".join(kept)

    def to_plan(args: Mapping[str, Any], question: str, sources: Sequence[str]) -> ToolPlan:
        allowed = set(tokenize(extractor.mask(question)))
        asked = [q.strip() for q in args.get("queries") or [] if isinstance(q, str) and q.strip()]
        queries = list(dict.fromkeys(q for q in (trim(a, allowed) for a in asked) if q))
        if not queries:
            reason = f"{GROUNDING}: запросов {asked} нет в вопросе" if asked else "модель не дала запросов"
            return ToolPlan(None, reason)
        return ToolPlan({"queries": queries[: extractor.max_queries]})

    schema = function_schema(
        "wikipedia",
        "Статьи русской Википедии: общеизвестные определения терминов, программ, протоколов, стандартов и законов. "
        "Не для внутренних правил, сроков и порядков компании.",
        {
            "queries": {
                "type": "array",
                "items": {"type": "string"},
                "description": "1–2 термина из вопроса, дословно: название программы, аббревиатура, номер закона",
            }
        },
        ["queries"],
    )
    return Route("wikipedia", schema, to_plan)
