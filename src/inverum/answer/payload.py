"""Схема ответа LLM и её разбор из текста."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, ConfigDict, ValidationError

from inverum.core.observability import traced

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")


class CitedQuote(BaseModel):
    model_config = ConfigDict(extra="ignore")
    source: int
    quote: str | None = None


class AnswerPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    answerable: bool
    answer: str | None = None
    citations: list[CitedQuote] = []
    missing: str | None = None


class BadPayload(ValueError):
    pass


@traced
def parse_payload(text: str) -> AnswerPayload:
    """Убирает блок рассуждений (<think>) и обрамление ```json, затем валидирует схему."""
    cleaned = _FENCE_RE.sub("", _THINK_RE.sub("", text).strip()).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise BadPayload("в ответе нет JSON-объекта")
    try:
        return AnswerPayload.model_validate(json.loads(cleaned[start : end + 1]))
    except json.JSONDecodeError as e:
        raise BadPayload(f"некорректный JSON: {e}") from e
    except ValidationError as e:
        raise BadPayload(f"JSON не соответствует схеме: {e.errors()[0]['msg']}") from e
