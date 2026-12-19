"""Вкладки интерфейса. Каждая — функция ``build(client, shared)``, которая создаёт компоненты внутри ``gr.Tab``."""

from inverum.ui.tabs import chat, evaluation, index, settings, trace, triage

__all__ = ["chat", "evaluation", "index", "settings", "trace", "triage"]
