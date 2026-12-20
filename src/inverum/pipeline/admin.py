"""Администрирование через HTTP: настройки, оценка, трейс, сводка индекса. Интерфейс /ui — клиент этих же эндпоинтов.

Настройки меняются в памяти сервиса и действуют до перезапуска. Наружу отдаётся их запись в виде ``--set``,
чтобы перенести в конфиг. Настройки запроса действуют сразу, настройки сборки — после ``POST /index``.
"""

from __future__ import annotations

import json
import os
import re
import types
import typing
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ValidationError

from inverum.core.config import BUILD_SECTIONS, EVAL_SECTIONS, RUNTIME_SECTIONS, AppConfig, is_hidden

# что можно менять: папка документов задаётся в POST /index, пути, порт и логи — только при запуске
EDITABLE = {**dict.fromkeys(RUNTIME_SECTIONS, "runtime"), **dict.fromkeys(BUILD_SECTIONS, "build"),
            **dict.fromkeys(EVAL_SECTIONS, "eval")}  # fmt: skip
EDITABLE.pop("source")
_ID_RE = re.compile(r"^[\w-]{1,64}$")


class EvalBusy(Exception):
    """Оценка уже идёт: вторая параллельно не запускается."""


class ConfigChange(BaseModel):
    values: dict[str, Any]  # "retrieval.k": 7, "external.wikipedia.denylist": ["Альфа"]


class TriageRequest(BaseModel):
    data_dir: str | None = None  # пусто — папка запуска (DATA_DIR), как в POST /index


class EvalRequest(BaseModel):
    # этапы оценки, по порядку выполнения
    self_check: bool = True  # самопроверка индекса: текст фрагмента должен найти сам фрагмент
    retrieval: bool = True  # поиск по вопросам golden dataset: метрики по документу, месту и фрагменту
    answers: bool = True  # прогонять вопросы через LLM; false — только поиск, быстро
    label: str | None = None


# ---------- описание настроек ----------


def config_fields(cfg: AppConfig, descriptions: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Поля формы настроек из pydantic-схемы: новое поле конфига появляется в форме само, кроме скрытых."""
    descriptions = descriptions or {}
    fields: list[dict[str, Any]] = []

    def walk(model: BaseModel, prefix: str, group: str) -> None:
        for name, info in type(model).model_fields.items():
            if is_hidden(info):
                continue  # вариант один — менять в форме нечего
            key, value = f"{prefix}.{name}", getattr(model, name)
            if isinstance(value, BaseModel):
                walk(value, key, group)
                continue
            kind, choices = _kind(info.annotation)
            parent = key.rsplit(".", 1)[0]
            fields.append({
                "key": key,
                "group": group,
                "type": kind,
                "choices": choices,
                "value": value if kind != "json" else _jsonable(value),
                "description": descriptions.get(key) or descriptions.get(parent, ""),
            })  # fmt: skip

    for section, group in EDITABLE.items():
        walk(getattr(cfg, section), section, group)
    return fields


def _kind(annotation: Any) -> tuple[str, list[Any] | None]:
    args = [a for a in typing.get_args(annotation) if a is not type(None)]
    if typing.get_origin(annotation) in (typing.Union, types.UnionType) and len(args) == 1:
        annotation = args[0]  # X | None
    if typing.get_origin(annotation) is Literal:
        return "choice", list(typing.get_args(annotation))
    if annotation is bool:
        return "bool", None
    if annotation in (int, float):
        return annotation.__name__, None
    if annotation in (str, Path):
        return "str", None
    return "json", None  # список, словарь: редактируется как JSON


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def toml_descriptions(path: Path) -> dict[str, str]:
    """Комментарии к настройкам из toml: ``ключ = значение  # пояснение`` и блок ``#``-строк над ключом."""
    out: dict[str, str] = {}
    section, above = "", []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if header := re.match(r"^\[([\w.]+)\]\s*(?:#\s*(.*))?$", line):
            section, above = header[1], []
            if header[2]:
                out[section] = header[2]
        elif re.match(r"^#\s*[\w.]+\s*=", line):
            above = []  # закомментированная (скрытая) настройка: не пояснение к следующему ключу
        elif line.startswith("#"):
            text = line.lstrip("#").strip()
            if text and not text.startswith("---"):
                above.append(text)
        elif match := re.match(r"^([\w]+)\s*=.*?(?:\s#\s*(.*))?$", line):
            key = f"{section}.{match[1]}" if section else match[1]
            out[key] = " ".join([*above, match[2] or ""]).strip()
            above = []
        elif not line:
            above = []
    return out


def set_option(cfg: AppConfig, values: Mapping[str, Any]) -> AppConfig:
    """Конфиг с изменёнными значениями; ошибка значения — ValueError с понятным текстом."""
    data = cfg.model_dump(mode="json")
    for key, value in values.items():
        parts = key.split(".")
        if len(parts) < 2 or parts[0] not in EDITABLE:
            raise ValueError(f"{key}: эту настройку здесь менять нельзя")
        section, *path, leaf = parts
        node = data[section]
        for part in path:
            node = node.get(part) if isinstance(node, dict) else None
        if not isinstance(node, dict) or leaf not in node:
            raise ValueError(f"{key}: нет такой настройки")
        node[leaf] = value
    try:
        return AppConfig.model_validate(data)
    except ValidationError as e:
        raise ValueError("; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())) from None


def as_set_option(key: str, value: Any) -> str:
    literal = json.dumps(value, ensure_ascii=False) if not isinstance(value, bool) else str(value).lower()
    return f"--set {key}={literal}"


# ---------- выбор папки ----------


def folder_view(path: Path, count: Any, root: Path | None = None) -> dict[str, Any]:
    """Папка для выбора в интерфейсе: подпапки, родитель, диски и сколько в ней документов.
    ``count(path)`` — сколько файлов возьмёт коннектор: ``(число, обойдена ли папка целиком)``;
    ``count = None`` — не считать (дерево папок раскрывает узел: нужны только подпапки).
    Скрытые и системные папки («.git», «$Recycle.Bin») и папки без доступа не показываются."""
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"папка не найдена: {path}")
    try:
        folders = sorted(
            (p.name for p in path.iterdir() if _visible(p) and (root is None or not p.is_symlink())),
            key=str.lower,
        )
    except OSError as e:
        raise FileNotFoundError(f"нет доступа к папке {path}: {type(e).__name__}") from None
    documents, complete = count(path) if count else (None, True)
    return {
        "path": str(path),
        "parent": str(path.parent) if path.parent != path and path != root else None,
        "folders": folders,
        "roots": [str(root)] if root else (os.listdrives() if hasattr(os, "listdrives") else ["/"]),
        "documents": documents,
        "complete": complete,
    }


def _visible(p: Path) -> bool:
    if p.name.startswith((".", "$")):
        return False
    try:
        return p.is_dir()
    except OSError:
        return False


# ---------- эндпоинты ----------


def create_router(state: Any) -> APIRouter:
    """``state`` — ServiceState сервиса (тип не импортируется, чтобы не было цикла)."""
    router = APIRouter(prefix="/admin", tags=["admin"])

    @router.get("/config")
    def get_config() -> dict[str, Any]:
        return state.config_view()

    @router.put("/config")
    def put_config(change: ConfigChange) -> dict[str, Any]:
        try:
            state.configure(change.values)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return state.config_view()

    @router.delete("/config")
    def reset_config() -> dict[str, Any]:
        state.configure(None)
        return state.config_view()

    @router.get("/index")
    def index_summary() -> dict[str, Any]:
        return state.index_view()

    @router.get("/folders")
    def folders(path: str | None = None, count: bool = True) -> dict[str, Any]:
        """Подпапки для выбора папки документов на машине сервиса; без ``path`` — текущая папка документов.
        ``count=false`` — без подсчёта документов (``documents = null``): быстро, для раскрытия дерева."""
        try:
            return state.folder_view(path, count)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e)) from None

    @router.post("/triage")
    def triage(req: TriageRequest) -> dict[str, Any]:
        """Отбор документов папки без индексации, как ``inverum triage --no-copy``: итог и группы на разбор.
        Отчёт пишется в var/triage/<triage_id>/; исходная папка не меняется."""
        try:
            return state.triage(req.data_dir)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e)) from None

    @router.post("/eval", status_code=202)
    def start_eval(req: EvalRequest) -> dict[str, Any]:
        """Запустить оценку в фоне. Ход и итог — GET /admin/eval. Пока идёт одна оценка, вторая — 409."""
        try:
            return state.start_eval(req.answers, req.label, req.self_check, req.retrieval)
        except EvalBusy as e:
            raise HTTPException(409, str(e)) from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @router.post("/llm/check")
    def check_llm() -> dict[str, Any]:
        """Проверить подключение к LLM коротким запросом с текущими настройками [llm]: ok, время, ответ модели
        или вид сбоя, причина и что проверить. Сбой LLM — не ошибка запроса: ответ 200 с ok = false."""
        return state.check_llm()

    @router.get("/eval")
    def eval_status() -> dict[str, Any]:
        """Последняя оценка: state idle | running | done | error; этап, сделано и всего шагов этапа; итог."""
        return dict(state.eval_job)

    @router.get("/report/{exp_id}", response_class=HTMLResponse)
    def report(exp_id: str) -> str:
        from inverum.eval.html_report import render_html

        root = state.cfg.experiments_dir() / exp_id
        if not _ID_RE.match(exp_id) or not (root / "results" / "metrics.json").exists():
            raise HTTPException(404, f"эксперимент {exp_id} не найден")
        return render_html(root, state.cfg.paths.templates / "eval")

    @router.get("/trace/{trace_id}")
    def trace(trace_id: str) -> dict[str, Any]:
        found = state.find_trace(trace_id) if _ID_RE.match(trace_id) else None
        if found is None:
            raise HTTPException(404, f"трейс {trace_id} не найден")
        return found

    return router
