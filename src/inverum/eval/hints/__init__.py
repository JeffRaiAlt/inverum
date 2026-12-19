"""Разборы подсказок golden dataset «где ответ» (``evidence_hint``): по одному модулю на стиль набора.

Каждый — класс с интерфейсом ``HintParser`` (core/interfaces.py), подключается в ``HINT_PARSERS``
(pipeline/factory.py) и выбирается настройкой ``eval.hint_parser``.
"""
