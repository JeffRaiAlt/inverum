"""Интерфейс /ui на Gradio: чат и администрирование. Тонкий клиент HTTP API сервиса, ядро не импортирует.

Вкладка — модуль с функцией ``build(client, shared)``; состав вкладок задан в ``app.TABS``.
"""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # без телеметрии: стенд может быть без интернета

from inverum.ui.app import build_ui, mount  # noqa: E402

__all__ = ["build_ui", "mount"]
