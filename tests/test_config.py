"""Конфиги в configs/ прописывают все поля модели: новая настройка не должна молча жить только в коде."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from inverum.core.config import EXTENDS, AppConfig, config_chain, is_hidden, load_config
from inverum.core.errors import ConfigError


def _is_app_config(path: Path) -> bool:
    """Конфиг приложения, а не другой toml из configs/ (например, пример решений отбора): есть его секции."""
    return bool(set(tomllib.loads(path.read_text(encoding="utf-8"))) & set(AppConfig.model_fields))


CONFIGS = sorted(p for p in (Path(__file__).resolve().parents[1] / "configs").glob("*.toml") if _is_app_config(p))
# основной конфиг перечисляет все поля; наследник (extends) — только то, что переопределяет
ROOTS = [p for p in CONFIGS if EXTENDS not in tomllib.loads(p.read_text(encoding="utf-8"))]
CHILDREN = [p for p in CONFIGS if p not in ROOTS]


def _commented(text: str) -> set[str]:
    """Полные ключи закомментированных строк ``# key = …`` с учётом секции: ``# type`` в [llm] — llm.type."""
    keys, section = set(), ""
    for line in text.splitlines():
        if header := re.match(r"^\[([\w.]+)\]", line):
            section = header[1] + "."
        elif match := re.match(r"^#\s*([\w.]+)\s*=", line):
            keys.add(section + match[1])
    return keys


def _missing(model: type[BaseModel], data: dict[str, Any], commented: set[str], prefix: str = "") -> list[str]:
    """Поля модели, которых нет в toml. Закомментированной строкой ``# key = …`` прописываются:
    скрытые настройки (вариант пока один) и поля с default None (в TOML нет null).
    Скрытая настройка, вписанная обычной строкой, — тоже ошибка: в конфиге её быть не должно."""
    missing = []
    for name, field in model.model_fields.items():
        key = prefix + name
        sub = field.annotation if isinstance(field.annotation, type) else None
        if is_hidden(field):
            if name in data or key not in commented:
                missing.append(f"{key} (скрытая: только строкой «# {name} = …»)")
        elif name not in data:
            if not (field.default is None and key in commented):
                missing.append(key)
        elif sub is not None and issubclass(sub, BaseModel) and isinstance(data[name], dict):
            missing += _missing(sub, data[name], commented, key + ".")
    return missing


@pytest.mark.parametrize("path", ROOTS, ids=lambda p: p.name)
def test_config_lists_every_field(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert _missing(AppConfig, tomllib.loads(text), _commented(text)) == [], f"допишите поля в {path.name} с подписью"


def test_configs_found() -> None:
    assert "inverum.toml" in {p.name for p in CONFIGS}
    assert "fast-eval.toml" in {p.name for p in CHILDREN}


@pytest.mark.parametrize("path", CHILDREN, ids=lambda p: p.name)
def test_child_config_loads(path: Path) -> None:
    """Наследник собирается целиком: родитель находится, опечатка в ключе — ошибка, как в основном конфиге."""
    cfg = load_config(path, env={})
    assert cfg.files[0] == path.name and cfg.files[-1] == "inverum.toml"


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_extends_merges_sections(tmp_path: Path) -> None:
    """Наследник меняет два ключа; остальное — от родителя, список заменяется целиком, цепочка из трёх файлов."""
    _write(tmp_path / "base.toml", '[source]\nroot = "x"\n[retrieval]\nk = 5\nretrievers = ["bm25", "dense"]\n')
    (tmp_path / "sub").mkdir()
    _write(tmp_path / "sub" / "mid.toml", 'extends = "../base.toml"\n[retrieval]\nretrievers = ["bm25"]\n')
    child = _write(tmp_path / "sub" / "child.toml", 'extends = "mid.toml"\n[eval]\nanswers = false\n')
    cfg = load_config(child, env={})
    assert cfg.retrieval.retrievers == ["bm25"] and cfg.retrieval.k == 5 and cfg.source.root == Path("x")
    assert cfg.eval.answers is False
    assert cfg.files == ["child.toml", "mid.toml", "base.toml"]
    assert [p.name for p in config_chain(child)] == cfg.files


def test_extends_overrides_go_on_top(tmp_path: Path) -> None:
    """Порядок: родитель < наследник < окружение < --set."""
    _write(tmp_path / "base.toml", '[source]\nroot = "x"\n[llm]\nmodel = "a"\ntemperature = 0.5\n')
    child = _write(tmp_path / "child.toml", 'extends = "base.toml"\n[llm]\nmodel = "b"\n')
    assert load_config(child, env={}).llm.model == "b"
    assert load_config(child, env={"LLM_MODEL": "c"}).llm.model == "c"
    assert load_config(child, ["llm.model=d"], env={"LLM_MODEL": "c"}).llm.model == "d"
    assert load_config(child, env={}).llm.temperature == 0.5


def test_extends_errors(tmp_path: Path) -> None:
    _write(tmp_path / "a.toml", 'extends = "b.toml"\n')
    _write(tmp_path / "b.toml", 'extends = "a.toml"\n')
    with pytest.raises(ConfigError, match="по кругу"):
        load_config(tmp_path / "a.toml", env={})
    _write(tmp_path / "orphan.toml", 'extends = "нет.toml"\n')
    with pytest.raises(ConfigError, match="не найден"):
        load_config(tmp_path / "orphan.toml", env={})
    _write(tmp_path / "base.toml", '[source]\nroot = "x"\n')
    _write(tmp_path / "typo.toml", 'extends = "base.toml"\n[eval]\nanswer = false\n')
    with pytest.raises(ConfigError, match="eval.answer"):
        load_config(tmp_path / "typo.toml", env={})


def test_device_does_not_change_build() -> None:
    """Где считать эмбеддинги (GPU/CPU) и каким пакетом — индекс тот же: build_id не меняется."""
    base = AppConfig.model_validate({"source": {"root": "."}})
    moved = base.model_copy(update={"embedding": base.embedding.model_copy(update={"device": "cpu", "batch_size": 4})})
    assert base.build_config_hash() == moved.build_config_hash()
    other = base.model_copy(update={"embedding": base.embedding.model_copy(update={"model": "другая"})})
    assert base.build_config_hash() != other.build_config_hash()


def test_env_variables() -> None:
    """Окружение перекрывает пути, порт и LLM; внешние инструменты настраиваются только в toml (EXTERNAL_* нет)."""
    env = {"DATA_DIR": "docs", "EXTERNAL_BASE_URL": "http://wiki.test/api.php", "EXTERNAL_ENABLED": "true"}
    path = next(p for p in ROOTS if p.name == "inverum.toml")
    cfg, plain = load_config(path, env=env), load_config(path, env={})
    assert cfg.source.root == Path("docs")
    assert cfg.external.wikipedia.base_url == "https://ru.wikipedia.org/w/api.php"
    assert cfg.external.tools == plain.external.tools  # EXTERNAL_ENABLED не меняет набор инструментов


def test_retry_pauses_fit_ask_limit() -> None:
    """Все паузы между повторами LLM вместе не дольше лимита ответа /ask (60 с); первая пауза — не больше потолка."""
    base = {"source": {"root": "."}}
    AppConfig.model_validate({**base, "llm": {"retries": 3, "retry_max_delay_s": 20}})  # 60 с — ещё можно
    with pytest.raises(ValueError, match="лимита"):
        AppConfig.model_validate({**base, "llm": {"retries": 4, "retry_max_delay_s": 20}})
    with pytest.raises(ValueError, match="retry_delay_s"):
        AppConfig.model_validate({**base, "llm": {"retry_delay_s": 10, "retry_max_delay_s": 5}})
