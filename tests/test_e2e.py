"""Smoke e2e: build -> search -> ask -> eval без сети и моделей (HashEmbedder + FakeLLMClient)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_config
from fastapi.testclient import TestClient

from inverum.core.config import AppConfig
from inverum.core.errors import ConfigError, LLMUnavailable
from inverum.core.observability import MemoryTraceSink
from inverum.eval.html_report import write_html
from inverum.llm.fake import FakeLLMClient
from inverum.pipeline.build import Builder
from inverum.pipeline.experiment import run_experiment
from inverum.pipeline.ingest_summary import format_summary
from inverum.pipeline.runtime import Runtime, resolve_build
from inverum.pipeline.service import create_app


def reply(messages: list) -> str:
    """Поддельная LLM: отвечает по первому источнику, если вопрос не про футбол."""
    question = messages[-1].content.rsplit("Вопрос:", 1)[-1]
    if "футбол" in question:
        return json.dumps({"answerable": False, "missing": "нет сведений"})
    return json.dumps({"answerable": True, "answer": "Ответ по источнику [1].", "citations": [{"source": 1}]})


def write_questions(path: Path) -> Path:
    """Вопросы в формате контракта; у двух — дословная цитата evidence_quote: поиск оценивается до фрагмента."""
    rows = [
        {"id": "q1", "question": "Какой таймаут соединения?", "expected_doc_ids": ["Регламент шлюза"],
         "expected_status": "answered", "evidence_quote": "Таймаут соединения составляет 30 секунд"},
        {"id": "q2", "question": "Сколько дней длится ежегодный отпуск?", "expected_doc_ids": ["Положение об отпусках"],
         "expected_status": "answered", "evidence_quote": ["28 календарных дней"]},
        {"id": "q3", "question": "Кто выиграл чемпионат по футболу?", "expected_status": "insufficient_evidence"},
        {"id": "q4", "question": "Какой таймаут?", "expected_doc_ids": ["Регламент шлюза"],
         "evidence_quote": "этой фразы в документе нет"},
    ]  # fmt: skip
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


def test_build_search_ask_eval(tmp_path: Path, dataset: Path) -> None:
    cfg = make_config(tmp_path, dataset, eval={"questions": str(write_questions(tmp_path / "questions.jsonl"))})

    shown: list[dict] = []
    first = Builder(cfg).build(on_parsed=shown.append)
    assert first.status == "created"
    assert Builder(cfg).build().status == "exists"  # те же входы — тот же build_id

    report = json.loads((first.paths.root / "ingest_report.json").read_text(encoding="utf-8"))
    assert (report["ok"], report["skipped"], report["failed"]) == (3, 1, 0)  # скан без текста пропущен
    assert report["summary"] == shown[0] and sum(shown[0]["outcomes"].values()) == shown[0]["files"]
    text = format_summary(shown[0])
    assert "скан.pdf — пропущено: no_text_layer" in text and "проверка корпуса" in text
    checks = json.loads((first.paths.root / "checks" / "corpus_checks.json").read_text(encoding="utf-8"))
    assert checks["ok"], checks["errors"]

    sink = MemoryTraceSink()
    runtime = Runtime(cfg, resolve_build(cfg, None), llm=FakeLLMClient([reply]), trace_sink=sink)
    top = runtime.retrieve("таймаут соединения", k=4)
    assert len(top) == 4 and "30 секунд" in top[0][0].text

    answer = runtime.planner.ask("Какой таймаут соединения?")
    assert answer.status == "answered" and answer.citations
    assert sink.traces[-1]["build_id"] == first.build_id

    exp = run_experiment(cfg, first.paths, llm=FakeLLMClient([reply]))
    retrieval = exp.metrics["retrieval"]  # до фрагмента: q1, q2; у q4 цитата не найдена
    assert retrieval["questions_with_quote"] == 3 and retrieval["questions_resolved"] == 2
    assert retrieval["by_retriever"]["bm25"]["hit@5"] == 1.0
    assert set(retrieval["by_retriever"]["bm25"]) == {"hit@1", "hit@3", "hit@5", "mrr@10"}
    problems = [p["problem"] for p in exp.metrics["questions_problems"]]
    assert problems == ["цитата не найдена: «этой фразы в документе нет»"]
    # в наборе нарочно есть почти-дубликат (PDF-копия регламента), поэтому не 1.0
    assert exp.metrics["chunk_self"]["by_retriever"]["hybrid"]["hit@1"] >= 0.7
    answers = exp.metrics["answers"]  # отказы и ссылки — по expected_status файла контракта
    assert answers["correct_refusal_rate"] == 1.0 and answers["false_refusal_rate"] == 0.0
    assert answers["valid_citations_rate"] == 1.0 and (answers["answerable"], answers["unanswerable"]) == (2, 1)
    assert (exp.root / "results" / "per_query.jsonl").exists() and (exp.root / "traces.jsonl").exists()
    html = write_html(exp.root, cfg.paths.templates / "eval").read_text(encoding="utf-8")
    assert "Поиск до фрагмента" in html and "цитата: «28 календарных дней»" in html and "<script" not in html
    registry = cfg.paths.var / "registry" / "experiments.jsonl"
    assert json.loads(registry.read_text(encoding="utf-8").splitlines()[-1])["exp_id"] == exp.exp_id


def test_dataset_b_needs_only_config(tmp_path: Path, dataset: Path) -> None:
    """Репетиция Dataset B: другая папка — другой build, код и промпты те же."""
    cfg_a = make_config(tmp_path, dataset)
    other = tmp_path / "other"
    other.mkdir()
    (dataset / "Кадры" / "Положение об отпусках.docx").rename(other / "отпуска.docx")
    cfg_b = AppConfig.model_validate({**cfg_a.model_dump(mode="json"), "source": {"root": str(other)}})
    a, b = Builder(cfg_a).build(), Builder(cfg_b).build()
    assert a.build_id != b.build_id
    runtime = Runtime(cfg_b, b.paths, llm=FakeLLMClient([reply]), trace_sink=MemoryTraceSink())
    assert "28 календарных дней" in runtime.retrieve("отпуск дней", 1)[0][0].text


def test_service_contract(tmp_path: Path, dataset: Path) -> None:
    """Сценарий приёмки по контракту: старт без индекса -> /index -> /ask; смена корпуса; деградации."""
    from inverum.index.embedders import HashEmbedder
    from inverum.pipeline.service import ServiceState

    # native: решение без модели LangChain — в тестах нет обращений к настоящей LLM (LangChain — test_langchain_planner)
    cfg = make_config(tmp_path, dataset, external={"tools": ["wikipedia"], "orchestrator": "native"})
    state = ServiceState(cfg, None, embedder=HashEmbedder(dim=512), llm=FakeLLMClient([reply] * 10),
                         trace_sink=MemoryTraceSink())  # fmt: skip
    client = TestClient(create_app(state))

    response = client.get("/health")
    assert response.headers["content-type"] == "application/json; charset=utf-8"  # PowerShell 5.1 и кириллица
    health = response.json()
    assert (health["status"], health["index_ready"], health["documents_indexed"]) == ("ok", False, 0)
    assert health["external_enabled"] is True
    assert client.post("/ask", json={"question": "Какой таймаут?"}).status_code == 503

    indexed = client.post("/index").json()  # без тела — каталог из конфига (DATA_DIR)
    assert indexed["status"] == "ok" and indexed["documents_indexed"] == 3 and indexed["chunks_indexed"] > 0
    assert client.get("/health").json()["index_ready"] is True

    answer = client.post("/ask", json={"question": "Какой таймаут соединения?", "top_k": 3}).json()
    assert answer["status"] == "answered" and answer["sources"]
    assert len(answer["retrieved"]) == 3 and [r["rank"] for r in answer["retrieved"]] == [1, 2, 3]
    doc_ids = {r["doc_id"] for r in answer["retrieved"]} | {s["doc_id"] for s in answer["sources"]}
    assert doc_ids <= {"Регламент шлюза", "Регламент шлюза (копия)", "Положение об отпусках"}  # имя файла
    assert answer["external_source"] == {"used": False, "status": "disabled"}  # local_only

    refused = client.post("/ask", json={"question": "Кто выиграл чемпионат по футболу?"}).json()
    assert refused["status"] == "insufficient_evidence" and refused["retrieved"]  # retrieved — всегда

    mixed = client.post("/ask", json={"question": "Какой таймаут?", "mode": "local_plus_external"})
    assert mixed.status_code == 200 and mixed.json()["external_source"]["status"] != "ok"

    other = tmp_path / "other"
    other.mkdir()
    (dataset / "Кадры" / "Положение об отпусках.docx").rename(other / "A-HR-001.docx")
    swapped = client.post("/index", json={"data_dir": str(other)}).json()
    assert swapped["documents_indexed"] == 1
    top = client.post("/ask", json={"question": "Сколько дней отпуска?"}).json()["retrieved"][0]
    assert top["doc_id"] == "A-HR-001"

    back = client.post("/index", json={}).json()  # без data_dir — снова DATA_DIR, а не прошлый каталог
    assert back["documents_indexed"] == 2
    assert client.post("/index", json={"data_dir": str(tmp_path / "нет")}).status_code == 400
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert (
        client.post("/search", json={"query": "порт", "k": 1}).json()["retrieved"][0]["doc_id"].startswith("Регламент")
    )


def test_service_llm_down(tmp_path: Path, dataset: Path) -> None:
    """LLM недоступна: статус error (не insufficient_evidence), но retrieved есть, HTTP 200."""
    from inverum.pipeline.service import ServiceState

    cfg = make_config(tmp_path, dataset)
    paths = Builder(cfg).build().paths
    down = FakeLLMClient([LLMUnavailable("ConnectError: connection refused")], healthy=False)
    runtime = Runtime(cfg, paths, llm=down, trace_sink=MemoryTraceSink())
    client = TestClient(create_app(ServiceState(cfg, runtime)))
    assert client.get("/ready").json()["llm"]["available"] is False
    answer = client.post("/ask", json={"question": "Какой таймаут?"})
    assert answer.status_code == 200
    body = answer.json()
    assert body["status"] == "error" and body["retrieved"] and body["error_message"]
    # причина от провайдера и что проверить — в ответе, их показывает чат
    error = body["detail"]["llm_error"]
    assert error == {"kind": "connect", "reason": "ConnectError: connection refused", "hint": error["hint"]}
    assert body["error_message"] == f"ConnectError: connection refused — {error['hint']}"
    # проверка подключения: настоящий запрос, сбой — 200 с ok = false и той же подсказкой
    check = client.post("/admin/llm/check").json()
    assert check["ok"] is False and check["kind"] == "connect" and check["hint"] == error["hint"]


def test_describe_components(tmp_path: Path, dataset: Path) -> None:
    """Сводка состава: компоненты и build видны, параметры (k, температура, пороги) — нет."""
    from inverum.pipeline.describe import describe

    cfg = make_config(tmp_path, dataset)
    paths = Builder(cfg).build().paths
    rows = dict(describe(cfg, "ask", config_path=Path("c.toml"), overrides=["llm.model=x"], build=paths))
    assert rows["конфиг"] == "c.toml + --set: llm.model"
    assert paths.build_id in rows["build"] and "соответствует конфигу" in rows["build"]
    assert rows["поиск"] == "hybrid/rrf: bm25 + dense" and "LLM" in rows and "промпт" in rows
    text = " ".join(rows.values())
    assert "temperature" not in text and "candidates" not in text
    assert dict(describe(cfg, "search", retriever="bm25"))["поиск"].startswith("bm25")
    assert "LLM" not in dict(describe(cfg, "search"))


def test_contract_eval(tmp_path: Path, dataset: Path) -> None:
    """Golden dataset контракта: HitRate@5 по doc_id и по категориям, run.jsonl по схеме POST /ask, эталон в отчёте."""
    rows = [
        {"id": "Q001", "question": "Какой таймаут соединения?", "mode": "local_only",
         "expected_doc_ids": ["Регламент шлюза"], "expected_status": "answered", "category": "single_hop",
         "reference_answer": "Таймаут соединения — 30 секунд.", "evidence_hint": "Регламент шлюза, п. 2"},
        {"id": "Q002", "question": "Сколько дней длится отпуск?", "mode": "local_plus_external",
         "expected_doc_ids": ["Положение об отпусках"], "category": "external_source"},
        {"id": "Q003", "question": "Кто выиграл чемпионат по футболу?", "expected_status": "insufficient_evidence",
         "category": "unanswerable", "expected_doc_ids": [], "reference_answer": "В документах нет."},
        {"id": "Q004", "question": "Какой таймаут?", "expected_doc_ids": ["Нет такого документа"],
         "category": "single_hop", "unknown_field": 1},
    ]  # fmt: skip
    questions = tmp_path / "questions.jsonl"
    questions.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    cfg = make_config(tmp_path, dataset, eval={"questions": str(questions)})
    exp = run_experiment(cfg, Builder(cfg).build().paths, llm=FakeLLMClient([reply]))

    docs = exp.metrics["retrieval_docs"]
    assert docs["questions"] == 3 and docs["by_retriever"]["bm25"]["hit_rate@5"] == 2 / 3
    assert set(docs["by_retriever"]) == {"bm25", "dense", "hybrid"}  # rerank выключен: из eval.retrievers его нет
    cats = docs["by_category"]  # unanswerable без expected_doc_ids в поиск не входит
    assert set(cats) == {"single_hop", "external_source"} and cats["single_hop"]["questions"] == 2
    assert cats["single_hop"]["hit_rate@5"]["bm25"] == 0.5 and cats["external_source"]["hit_rate@5"]["bm25"] == 1.0
    places = exp.metrics["retrieval_places"]  # evidence_hint «Регламент шлюза, п. 2» -> раздел 2 документа
    assert (places["questions"], places["places"]) == (1, 1) and set(places["by_retriever"]) == set(
        docs["by_retriever"]
    )
    assert places["by_retriever"]["bm25"]["hit_rate@5"] == 1.0 and set(places["by_category"]) == {"single_hop"}
    cited = exp.metrics["answer_places"]  # ссылки ответа Q001 ведут в раздел 2 регламента
    assert (cited["questions"], cited["answered"]) == (1, 1) and set(cited["by_category"]) == {"single_hop"}
    problem = {"id": "Q004", "doc_id": "Нет такого документа", "problem": "нет в корпусе"}
    assert exp.metrics["questions_problems"] == [problem]
    contract = exp.metrics["contract_answers"]
    assert contract["status_agreement"] == 1.0
    assert contract["status_agreement_by_category"] == {"single_hop": 1.0, "unanswerable": 1.0}

    run = [json.loads(line) for line in (exp.root / "results" / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in run] == ["Q001", "Q002", "Q003", "Q004"]
    assert "reference_answer" not in run[0]  # run.jsonl — строго схема /ask
    first = run[0]
    for key in ("question", "status", "answer", "sources", "retrieved", "external_source", "latency_ms"):
        assert key in first
    assert first["retrieved"][0]["doc_id"] in {"Регламент шлюза", "Регламент шлюза (копия)"}
    assert run[1]["external_source"]["status"] == "disabled" and run[2]["status"] == "insufficient_evidence"
    page = write_html(exp.root, cfg.paths.templates / "eval").read_text(encoding="utf-8")
    for text in ("Поиск по doc_id", "По категориям", "Проблемы golden dataset", "Таймаут соединения — 30 секунд.",
                 "Регламент шлюза, п. 2"):  # fmt: skip
        assert text in page


def test_eval_golden_with_custom(tmp_path: Path, dataset: Path) -> None:
    """Один golden dataset: вопросы эксперта и наши (custom) в одном файле; custom — вне итогов контракта;
    id не повторяются."""
    expert = {"id": "Q1", "question": "Какой таймаут соединения?", "expected_status": "answered"}
    custom = {"id": "CU-01", "question": "Курс доллара на 10.12.2026?", "mode": "local_plus_external",
              "category": "custom", "expected_status": "insufficient_evidence", "expected_tools": ["cbr_rate"],
              "expected_value": "82,7961"}  # fmt: skip
    golden = tmp_path / "golden.jsonl"
    golden.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in (expert, custom)), encoding="utf-8")
    cfg = make_config(tmp_path, dataset, eval={"questions": str(golden), "retrievers": ["bm25", "hybrid"]})
    exp = run_experiment(cfg, Builder(cfg).build().paths, llm=FakeLLMClient([reply]))
    assert set(exp.metrics["chunk_self"]["by_retriever"]) == {"bm25", "hybrid"}  # только eval.retrievers

    contract = exp.metrics["contract_answers"]
    assert contract["statuses"] == {"answered": 1} and contract["status_agreement"] == 1.0  # без custom
    assert set(contract["status_agreement_by_category"]) == {"без категории", "custom"}
    assert exp.metrics["tools_skipped"].startswith("external.tools пуст")
    answers = [json.loads(x) for x in (exp.root / "results" / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert answers[1]["called_tools"] == [] and answers[1]["value_in_answer"] is False

    duplicate = tmp_path / "dup.jsonl"
    duplicate.write_text(json.dumps(expert) + "\n" + json.dumps(expert) + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Q1"):
        run_experiment(make_config(tmp_path, dataset, eval={"questions": str(duplicate)}),
                       Builder(cfg).build().paths, llm=FakeLLMClient([reply]))  # fmt: skip
