"""Адаптер: файл -> выбор парсера по сигнатуре -> разбор -> цепочка нормализаторов."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

from inverum.core.errors import NoTextLayer
from inverum.core.interfaces import Normalizer, Parser, RawSource
from inverum.core.models import Document
from inverum.core.observability import get_logger, traced
from inverum.ingest.detect import detect_format

log = get_logger(__name__)


@dataclass
class IngestOutcome:
    source: RawSource
    status: Literal["ok", "skipped", "failed"]
    format: str
    parser: str | None = None
    document: Document | None = None
    reason: str | None = None
    normalizers: dict[str, int] = field(default_factory=dict)  # сколько блоков удалено каждым шагом


class Ingestor:
    def __init__(
        self,
        parsers: Mapping[str, Parser],
        normalizers: Sequence[Normalizer],
        on_error: Literal["skip", "fail"] = "skip",
        max_file_mb: int = 100,
    ) -> None:
        self.parsers = parsers
        self.normalizers = normalizers
        self.on_error = on_error
        self.max_bytes = max_file_mb * 1024 * 1024

    @traced
    def ingest(self, source: RawSource) -> IngestOutcome:
        if source.size > self.max_bytes:
            return IngestOutcome(source, "skipped", "?", reason=f"too_large: {source.size} байт")
        fmt = detect_format(source.path)
        parser = self.parsers.get(fmt)
        if parser is None:
            log.warning("unsupported_format", path=source.rel_path, format=fmt)
            return IngestOutcome(source, "skipped", fmt, reason=f"unsupported_format: {fmt}")
        try:
            doc = parser.parse(source)
        except NoTextLayer as e:
            log.warning("no_text_layer", path=source.rel_path, detail=str(e))
            return IngestOutcome(source, "skipped", fmt, parser.name, reason="no_text_layer")
        except Exception as e:
            if self.on_error == "fail":
                raise
            log.error("parse_failed", path=source.rel_path, parser=parser.name, exc_info=True)
            return IngestOutcome(source, "failed", fmt, parser.name, reason=f"{type(e).__name__}: {e}")

        removed: dict[str, int] = {}
        for norm in self.normalizers:
            before = len(doc.blocks)
            doc = norm(doc)
            removed[norm.name] = before - len(doc.blocks)
        return IngestOutcome(source, "ok", fmt, parser.name, document=doc, normalizers=removed)
