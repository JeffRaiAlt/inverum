"""Отбор документов (docs/triage.md §10): правила, ручные решения, детерминированность, встраивание в build."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import pytest
from conftest import HOLIDAYS, REGULATION, make_config, make_docx

from inverum.core.errors import ConfigError, TriageQuarantine
from inverum.core.interfaces import RawSource
from inverum.pipeline.build import Builder, expected_build_id
from inverum.pipeline.selection import run_triage
from inverum.triage.minhash import MAX_MISS, NUM_PERM, ContentSimilarity, bands, jaccard_exact, signatures
from inverum.triage.names import NameNormalizer
from inverum.triage.rules import DEFAULT_NAME_NOISE, TriageDecisions, TriageRules, load_decisions, load_rules
from inverum.triage.triage import Candidate, Triage

SSL_2024 = (
    "Регламент настройки SSL на серверах компании. Сертификаты выпускает удостоверяющий центр компании. "
    "Срок действия сертификата составляет 365 дней. Перевыпуск выполняется не позднее чем за 30 дней до "
    "окончания срока действия. Закрытый ключ хранится только на сервере и не передаётся по почте. "
    "Минимальная версия протокола TLS 1.2, устаревшие наборы шифров отключаются. Ответственным за "
    "своевременный перевыпуск назначается администратор сервера. Журнал выпуска сертификатов ведёт "
    "служба информационной безопасности. Проверка конфигурации проводится ежеквартально."
)
SSL_2025 = SSL_2024.replace("365 дней", "398 дней").replace("TLS 1.2", "TLS 1.3")
ORDER_12 = (
    "Приказ номер 12. Премировать сотрудников отдела продаж по итогам первого квартала в размере "
    "двадцати процентов оклада за выполнение плана по выручке и привлечение новых клиентов."
)
ORDER_13 = (
    "Приказ номер 13. Наградить почётной грамотой инженеров службы эксплуатации за ликвидацию аварии "
    "на подстанции и восстановление электроснабжения в течение шести часов."
)


def src(rel: str, content: str | bytes = b"x") -> RawSource:
    data = content.encode("utf-8") if isinstance(content, str) else content
    return RawSource(Path(rel), rel, hashlib.sha256(data).hexdigest(), len(data), "2026-01-01T00:00:00+00:00")


def rules(*extra: dict, defaults: bool = True) -> TriageRules:
    base = [
        {"id": "temp", "type": "filename_pattern", "patterns": ["~$*"], "action": "skip"},
        {"id": "drafts", "type": "filename_pattern", "patterns": ["*черновик*"], "action": "skip"},
        {"id": "copies", "type": "exact_duplicate"},
        {"id": "empty", "type": "too_little_text", "min_chars": 20},
        {"id": "versions", "type": "similar_group", "mode": "both", "name_similarity": 0.9, "content_similarity": 0.6},
    ]
    return TriageRules.model_validate({"rule": (base if defaults else []) + list(extra)})


def run(triage: Triage, files: dict[str, str]) -> dict[str, str]:
    sources = [src(p, t) for p, t in files.items()]
    pre = triage.pre(sources)
    cands = [Candidate(s.rel_path, s.sha256, files[s.rel_path]) for s in pre.to_parse]
    post, _ = triage.post(cands, pre.stale)  # to_parse: нерешённые + оставленные вручную («якоря»)
    return {p: d.status for p, d in {**pre.decisions, **post}.items()}


# ---------- названия и сходство ----------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Папка/Регламент SSL (1).docx", "регламент ssl"),
        ("Регламент SSL - копия.docx", "регламент ssl"),
        ("Регламент_SSL_v2_final.docx", "регламент ssl"),
        ("Регламент SSL ред.2025.docx", "регламент ssl"),
        ("Приказ № 12 от 01.02.2025.pdf", "приказ № 12 от 01.02.2025"),  # номера и даты остаются
        ("Renewal plan.docx", "renewal plan"),  # «new» внутри слова не вырезается
        ("Ёлка новая.docx", "елка"),
    ],
)
def test_name_normalization(name: str, expected: str) -> None:
    assert NameNormalizer(DEFAULT_NAME_NOISE)(name) == expected


def test_minhash_estimates_jaccard() -> None:
    ssl24, ssl25, order, empty = signatures([SSL_2024, SSL_2025, ORDER_12, ""], num_perm=256)
    assert ssl24.jaccard(ssl25) == pytest.approx(jaccard_exact(SSL_2024, SSL_2025), abs=0.1)  # type: ignore[union-attr]
    assert ssl24.jaccard(order) < 0.1  # type: ignore[union-attr]
    assert empty is None  # у пустого текста сигнатуры нет
    assert jaccard_exact("", "") == 0  # и он ни на что не похож, даже на себя


def test_lsh_finds_only_similar_pairs() -> None:
    texts = [SSL_2024, ORDER_12, SSL_2025, "", "  ...  ", ORDER_12]
    content = ContentSimilarity(texts)
    pairs = content.pairs(threshold=0.3)
    assert set(pairs) == {(0, 2), (1, 5)}  # пустые тексты в пары не попадают
    assert pairs[(1, 5)] == 1.0 and pairs[(0, 2)] == jaccard_exact(SSL_2024, SSL_2025)  # точный Жаккар
    assert ContentSimilarity(texts).pairs(threshold=0.3) == pairs  # одинаково при повторе


@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.6, 0.75, 0.9, 0.99])
def test_lsh_bands_keep_pairs_at_threshold(threshold: float) -> None:
    b, r = bands(threshold)
    assert b * r <= NUM_PERM
    assert (1 - threshold**r) ** b <= MAX_MISS  # пару на самом пороге LSH пропускает редко
    assert r == 1 or (1 - threshold ** (r + 1)) ** (NUM_PERM // (r + 1)) > MAX_MISS  # r — наибольшее такое


def test_lsh_recall_near_threshold() -> None:
    """Пары около порога LSH не теряет: кандидаты ищутся с запасом, решает точный Жаккар."""
    texts = []
    for k in range(40):  # у каждой пары свой текст; замена каждого 30-го…16-го слова — Жаккар от ~0,71 до ~0,53
        base = [f"слово{k}_{i}" for i in range(400)]
        changed = [f"иное{k}_{i}" if i % (30 - k % 8 * 2) == 0 else w for i, w in enumerate(base)]
        texts += [" ".join(base), " ".join(changed)]
    found = ContentSimilarity(texts).pairs(threshold=0.6)
    expected = {(i, i + 1) for i in range(0, len(texts), 2) if jaccard_exact(texts[i], texts[i + 1]) >= 0.6}
    assert 5 < len(expected) < 40  # часть пар выше порога, часть ниже
    assert set(found) == expected  # выше порога найдены все, лишних нет


# ---------- правила ----------


def test_rules_file_is_strict(tmp_path: Path) -> None:
    bad = tmp_path / "rules.toml"
    bad.write_text('[[rule]]\nid = "x"\ntype = "similar_group"\nname_similarty = 0.9\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="name_similarty"):
        load_rules(bad)
    bad.write_text(
        '[[rule]]\nid = "x"\ntype = "filename_pattern"\npatterns = ["*"]\naction = "delete"\n', encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="action"):
        load_rules(bad)
    assert [r.id for r in load_rules(tmp_path / "нет.toml").rule] == ["temp-files", "exact-copies"]


def test_rules_table() -> None:
    files = {
        "~$Регламент.docx": "lock",
        "Регламент SSL черновик.docx": SSL_2024 + " черновик",
        "Регламент SSL.docx": SSL_2024,
        "Архив/Регламент SSL.docx": SSL_2024,  # точная копия в другой папке
        "Регламент SSL ред.2025.docx": SSL_2025,
        "Приказ № 12 о премировании.docx": ORDER_12,
        "Приказ № 13 о премировании.docx": ORDER_13,
        "Пустой.docx": "мало",
    }
    assert run(Triage(rules()), files) == {
        "~$Регламент.docx": "skip",
        "Регламент SSL черновик.docx": "skip",
        "Архив/Регламент SSL.docx": "duplicate",  # основной из копий — ближе к корню
        "Регламент SSL.docx": "quarantine",  # и он же в группе с новой редакцией
        "Регламент SSL ред.2025.docx": "quarantine",
        "Приказ № 12 о премировании.docx": "keep",  # названия похожи, содержимое — нет
        "Приказ № 13 о премировании.docx": "keep",
        "Пустой.docx": "skip",
    }


def test_versions_group_and_name_mode() -> None:
    files = {"Регламент SSL.docx": SSL_2024, "Регламент SSL ред.2025.docx": SSL_2025, "Приказ № 12.docx": ORDER_12}
    assert run(Triage(rules()), files) == {
        "Регламент SSL.docx": "quarantine",
        "Регламент SSL ред.2025.docx": "quarantine",
        "Приказ № 12.docx": "keep",
    }
    orders = {"Приказ № 12 о премировании.docx": ORDER_12, "Приказ № 13 о премировании.docx": ORDER_13}
    name_only = rules({"id": "names", "type": "similar_group", "mode": "name", "name_similarity": 0.9}, defaults=False)
    assert set(run(Triage(name_only), orders).values()) == {"quarantine"}  # режим name даёт ложную группу


def test_renamed_copy_found_by_content() -> None:
    files = {"Регламент SSL.docx": SSL_2024, "Настройка сертификатов.docx": SSL_2025}
    content = rules(
        {"id": "renamed", "type": "similar_group", "mode": "content", "content_similarity": 0.5}, defaults=False
    )
    assert set(run(Triage(content), files).values()) == {"quarantine"}
    assert set(run(Triage(rules()), files).values()) == {"keep"}  # в режиме both разные имена не группируются


# ---------- ручные решения ----------


def test_manual_decisions_override_rules() -> None:
    old, new = src("Регламент SSL.docx", SSL_2024), src("Регламент SSL ред.2025.docx", SSL_2025)
    files = {"Регламент SSL.docx": SSL_2024, "Регламент SSL ред.2025.docx": SSL_2025}
    decisions = TriageDecisions.model_validate(
        {
            "group": [
                {
                    "keep": {"path": new.rel_path, "sha256": new.sha256},
                    "drop": [{"path": old.rel_path, "sha256": old.sha256}],
                }
            ]
        }
    )
    assert run(Triage(rules(), decisions), files) == {
        "Регламент SSL.docx": "drop",
        "Регламент SSL ред.2025.docx": "keep",
    }

    # новая третья версия попадает в карантин рядом с оставленной вручную — «якорем»
    files["Регламент SSL (2).docx"] = SSL_2025 + " Изменение: проверка конфигурации проводится ежемесячно."
    out = run(Triage(rules(), decisions), files)
    assert out["Регламент SSL (2).docx"] == "quarantine" and out["Регламент SSL ред.2025.docx"] == "keep"


def test_separate_and_stale() -> None:
    files = {"Регламент SSL.docx": SSL_2024, "Регламент SSL ред.2025.docx": SSL_2025}
    a, b = (src(p, t) for p, t in files.items())
    separate = TriageDecisions.model_validate(
        {"separate": [{"files": [{"path": a.rel_path, "sha256": a.sha256}, {"path": b.rel_path, "sha256": b.sha256}]}]}
    )
    assert set(run(Triage(rules(), separate), files).values()) == {"keep"}

    stale = TriageDecisions.model_validate({"file": [{"path": a.rel_path, "sha256": "0" * 64, "status": "drop"}]})
    triage = Triage(rules(), stale)
    pre = triage.pre([a, b])
    assert pre.stale == [a.rel_path] and a.rel_path not in pre.decisions  # файл изменился — снова проходит правила


def test_contradicting_decisions() -> None:
    ref = {"path": "a.docx", "sha256": "0" * 64}
    with pytest.raises(ConfigError, match="противоречат"):
        Triage(
            rules(), TriageDecisions.model_validate({"file": [{**ref, "status": "keep"}, {**ref, "status": "drop"}]})
        )


def test_order_independent() -> None:
    files = {f"Регламент SSL {i}.docx": SSL_2024 + f" Пункт {i}." for i in range(5)} | {"Приказ.docx": ORDER_12}
    forward = run(Triage(rules()), files)
    backward = run(Triage(rules()), dict(reversed(list(files.items()))))
    assert forward == backward


# ---------- сборка и команда triage ----------


def dirty_dataset(root: Path) -> Path:
    make_docx(root / "Регламент шлюза.docx", REGULATION)
    (root / "Архив").mkdir(parents=True)
    (root / "Архив" / "Регламент шлюза.docx").write_bytes((root / "Регламент шлюза.docx").read_bytes())
    new = [(k, v.replace("30 секунд", "45 секунд") if isinstance(v, str) else v) for k, v in REGULATION]
    make_docx(root / "Регламент шлюза ред.2025.docx", new)
    make_docx(root / "Кадры" / "Положение об отпусках.docx", HOLIDAYS)
    return root


def snapshot(root: Path) -> dict[str, tuple[str, int]]:
    return {
        str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_build_skips_quarantine_and_keeps_aliases(tmp_path: Path) -> None:
    raw = dirty_dataset(tmp_path / "raw")
    rules_file = tmp_path / "rules.toml"
    rules_file.write_text(
        'version = 1\n[[rule]]\nid = "copies"\ntype = "exact_duplicate"\n'
        '[[rule]]\nid = "versions"\ntype = "similar_group"\n',
        encoding="utf-8",
    )
    cfg = make_config(tmp_path, raw, triage={"rules": str(rules_file)})
    before = snapshot(raw)

    run_ = run_triage(cfg)
    assert snapshot(raw) == before  # исходники не изменились
    assert run_.selection.counts()["quarantine"] == 2
    review = list((run_.root / "review").iterdir())
    assert len(review) == 1 and (review[0] / "group.md").exists()
    template = (run_.root / "decisions_template.toml").read_text(encoding="utf-8")
    assert "[[group]]" in template
    assert len(tomllib.loads(template)["group"]) == 1  # заготовка — корректный TOML
    assert (run_.root / "report.csv").read_bytes().startswith(b"\xef\xbb\xbf")  # BOM для Excel
    summary = (run_.root / "summary.md").read_text(encoding="utf-8")
    assert "## Точные копии: 1" in summary
    assert "| Архив/Регламент шлюза.docx | Регламент шлюза.docx |" in summary  # копия -> оригинал
    assert "| 2 | Регламент шлюза ред.2025.docx, Регламент шлюза.docx |" in summary  # все файлы группы

    result = Builder(cfg).build()
    docs = [json.loads(line) for line in result.paths.documents.read_text(encoding="utf-8").splitlines()]
    assert [d["source_path"] for d in docs] == ["Кадры/Положение об отпусках.docx"]  # версии шлюза ждут решения
    manifest = json.loads(result.paths.manifest.read_text(encoding="utf-8"))
    assert manifest["triage"]["quarantine"] == 2 and manifest["triage"]["duplicate"] == 1

    # решение из шаблона: оставить новую редакцию -> новый build, в индексе новая редакция с алиасом копии
    decisions = tmp_path / "decisions.toml"
    new_ref = next(line for line in template.splitlines() if "ред.2025" in line)
    rest = [line for line in template.splitlines() if line.strip().startswith("{") and "ред.2025" not in line]
    decisions.write_text(
        "version = 1\n[[group]]\nkeep = [\n" + new_ref + "\n]\ndrop = [\n" + "\n".join(rest) + "\n]\n",
        encoding="utf-8",
    )
    cfg2 = make_config(tmp_path, raw, triage={"rules": str(rules_file), "decisions": str(decisions)})
    assert expected_build_id(cfg2) != result.build_id
    docs2 = [
        json.loads(line) for line in Builder(cfg2).build().paths.documents.read_text(encoding="utf-8").splitlines()
    ]
    assert sorted(d["source_path"] for d in docs2) == [
        "Кадры/Положение об отпусках.docx",
        "Регламент шлюза ред.2025.docx",
    ]
    assert snapshot(raw) == before


def test_aliases_for_exact_copies(tmp_path: Path) -> None:
    raw = dirty_dataset(tmp_path / "raw")
    (raw / "Регламент шлюза ред.2025.docx").unlink()
    result = Builder(make_config(tmp_path, raw)).build()  # правила по умолчанию: temp-files + exact-copies
    docs = {
        d["source_path"]: d for d in map(json.loads, result.paths.documents.read_text(encoding="utf-8").splitlines())
    }
    assert docs["Регламент шлюза.docx"]["meta"]["aliases"] == ["Архив/Регламент шлюза.docx"]
    assert "Архив/Регламент шлюза.docx" not in docs


def test_fail_on_quarantine(tmp_path: Path) -> None:
    raw = dirty_dataset(tmp_path / "raw")
    rules_file = tmp_path / "rules.toml"
    rules_file.write_text('[[rule]]\nid = "versions"\ntype = "similar_group"\n', encoding="utf-8")
    cfg = make_config(tmp_path, raw, triage={"rules": str(rules_file), "fail_on_quarantine": True})
    with pytest.raises(TriageQuarantine):
        Builder(cfg).build()


def test_examples_are_valid() -> None:
    """Образцы правил и решений в configs/ проходят ту же строгую проверку, что и рабочие файлы."""
    configs = Path(__file__).parents[1] / "configs"
    rules = load_rules(configs / "triage_rules-example.toml")
    assert {r.type for r in rules.rule} == {
        "filename_pattern", "exact_duplicate", "file_size", "too_little_text", "similar_group"
    }  # fmt: skip
    decisions = load_decisions(configs / "triage_decisions-example.toml")
    assert (len(decisions.group), len(decisions.separate), len(decisions.file)) == (1, 1, 1)
    assert decisions.forced()["Архив/Старое положение.pdf"][0] == "drop"
