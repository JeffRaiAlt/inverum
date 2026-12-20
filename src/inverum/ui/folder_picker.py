"""Выбор папки документов на машине сервиса: дерево папок, поле пути и сколько в папке документов.

Дерево — стандартный ``gr.FileExplorer``, но папки для него перечисляет сервис (``GET /admin/folders``), а не
процесс интерфейса: индексируется папка там, где сервис, и при ``serve.restrict_folders`` выше ``source.root``
не подняться. Верхний уровень дерева — диски (или разрешённый корень), файлы не показываются.
Используется на вкладках «Индекс» и «Отбор».
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import gradio as gr
from gradio.components.base import server
from gradio.components.file_explorer import FileExplorerData

from inverum.client import ApiClient, ApiError


def folder_tree(client: ApiClient, **kwargs: Any) -> gr.FileExplorer:
    """Стандартный ``gr.FileExplorer``, которому папки отдаёт сервис. Узел — путь сегментами:
    ``["C:\\", "data", "docs"]``, первый сегмент — корень (диск или разрешённый корень); значение — полный путь.

    Не подкласс: Gradio на каждый подкласс компонента пишет рядом с модулем файл .pyi. Серверную функцию
    и пре/постобработку подменяем на экземпляре — так же Gradio делает в ``gr.HTML(server_functions=...)``."""
    tree = gr.FileExplorer(file_count="single", root_dir=".", **kwargs)  # root_dir не используется
    roots: list[str] = []  # корни верхнего уровня, как их отдал сервис

    def ls(subdirectory: list[str] | None = None) -> list[dict[str, Any]]:
        """Подпапки узла; узел не раскрывается (нет доступа, папка исчезла) — пустой список."""
        try:
            if not subdirectory:
                roots[:] = client.folders(count=False)["roots"]
                names = roots
            else:
                names = client.folders(join(subdirectory), count=False)["folders"]
        except ApiError:
            return []
        return [{"name": n, "type": "folder", "valid": True} for n in names]

    # «.» внутри раскрытой папки — стандартный пункт FileExplorer «выбрать саму папку»
    def preprocess(payload: FileExplorerData | None) -> str | None:
        parts = [p for p in payload.root[0] if p != "."] if payload and payload.root else []
        return join(parts) if parts else None

    def postprocess(value: str | list[str] | None) -> FileExplorerData | None:
        if not value or isinstance(value, list):
            return None
        return FileExplorerData(root=[[*split(value, roots), "."]])

    server_ls = server(ls)
    tree.ls = server_ls  # type: ignore[method-assign]
    tree.server_fns = [server_ls]
    tree.preprocess = preprocess  # type: ignore[method-assign]
    tree.postprocess = postprocess  # type: ignore[method-assign]
    return tree


def join(parts: list[str]) -> str:
    return os.path.join(*parts)


def split(path: str, roots: list[str]) -> list[str]:
    """Путь -> сегменты узла дерева: сначала корень из ``roots`` (диск или разрешённый корень), потом подпапки."""
    for root in sorted(roots, key=len, reverse=True):
        base = root.rstrip("\\/")
        if path == root or path.rstrip("\\/") == base:
            return [root]
        if path.startswith(base) and path[len(base)] in "\\/":
            return [root, *Path(path[len(base) + 1 :]).parts]
    return list(Path(path).parts)


def describe(view: dict[str, Any]) -> str:
    n = view["documents"]
    if not view["complete"]:
        return f"Файлов для разбора (`source.include`): **не меньше {n}** — папка большая, просмотрена не целиком"
    return f"Файлов для разбора (`source.include`, с подпапками): **{n}** · подпапок: {len(view['folders'])}"


def picker(client: ApiClient, shared: Any, label: str = "Папка с документами") -> gr.Textbox:
    """Поле пути и дерево папок; возвращает поле пути — его значение и есть выбранная папка.
    При открытии страницы — текущая папка документов сервиса."""
    with gr.Group():
        path = gr.Textbox(label=label, info="Отметьте папку в дереве или вставьте путь и нажмите Enter.")
        tree = folder_tree(client, label="Папки на машине сервиса", max_height=360)
        info = gr.Markdown(padding=True)

    def show(target: str | None) -> tuple[Any, Any, str]:
        """Путь из поля или из дерева -> поле, отметка в дереве, сколько документов."""
        try:
            view = client.folders((target or "").strip() or None)
        except ApiError as e:
            return gr.update(), gr.update(), f"Ошибка: {e}"
        return view["path"], view["path"], describe(view)

    def picked(target: str | None) -> tuple[Any, Any, str]:
        if not target:  # отметку сняли — выбранная папка остаётся прежней
            return gr.update(), gr.update(), gr.update()
        return show(target)

    path.submit(show, path, [path, tree, info])
    tree.input(picked, tree, [path, tree, info])  # input — только действие пользователя, не обновление из show
    shared.components.setdefault("on_load", []).append((lambda: show(None), [path, tree, info]))
    return path
