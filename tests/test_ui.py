"""Админ-API и интерфейс /ui. Интерфейс проверяется на уровне сборки и форматирования, без браузера."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from conftest import make_config
from fastapi.testclient import TestClient
from test_rerank import GOOD

from inverum.core.config import AppConfig
from inverum.core.observability import MemoryTraceSink
from inverum.index.embedders import HashEmbedder
from inverum.llm.fake import FakeLLMClient
from inverum.pipeline import admin
from inverum.pipeline.service import ServiceState, create_app

CONFIG = Path(__file__).parents[1] / "configs" / "inverum.toml"


@pytest.fixture
def client(tmp_path: Path, dataset: Path) -> TestClient:
    cfg = make_config(tmp_path, dataset, serve={"ui": False})
    state = ServiceState(cfg, None, embedder=HashEmbedder(dim=512), llm=FakeLLMClient([GOOD] * 20),
                         config_path=CONFIG)  # fmt: skip
    c = TestClient(create_app(state))
    assert c.post("/index", json={}).status_code == 200
    return c


def test_config_form_comes_from_schema_with_toml_comments() -> None:
    cfg = AppConfig.model_validate({"source": {"root": "."}})
    fields = {f["key"]: f for f in admin.config_fields(cfg, admin.toml_descriptions(CONFIG))}
    assert fields["retrieval.k"]["type"] == "int" and fields["retrieval.k"]["group"] == "runtime"
    assert fields["external.wikipedia.timeout_s"]["value"] == 5  # вложенные секции раскрываются
    assert fields["answer.mode"]["choices"] == ["answer", "auto"]
    assert fields["external.wikipedia.denylist"]["type"] == "json"
    assert fields["chunking.max_tokens"]["group"] == "build"
    assert "ЭКСПЕРИМЕНТАЛЬНО" in fields["index.analyzer.canonical"]["description"]  # блок комментариев над ключом
    assert "разметки файла" in fields["normalize.detect_sections"]["description"]
    assert not any(k.startswith(("source.", "paths.", "serve.")) for k in fields)
    assert not {"chunking.strategy", "llm.type", "ingest.pdf.engine"} & set(fields)  # скрытые: вариант один
    assert "скрыто" not in fields["chunking.max_tokens"]["description"]  # строка скрытой — не пояснение соседа


def test_runtime_settings_apply_at_once_build_settings_wait_for_index(client: TestClient) -> None:
    view = client.put("/admin/config", json={"values": {"retrieval.k": 2}}).json()
    assert view["changes"] == ["--set retrieval.k=2"] and not view["reindex_needed"]
    assert len(client.post("/ask", json={"question": "Какой таймаут?", "top_k": 2}).json()["retrieved"]) == 2

    view = client.put("/admin/config", json={"values": {"chunking.max_tokens": 100}}).json()
    assert view["reindex_needed"] and len(view["changes"]) == 2
    client.post("/index", json={})
    assert not client.get("/admin/config").json()["reindex_needed"]

    assert client.delete("/admin/config").json()["changes"] == []


@pytest.mark.parametrize(
    "values", [{"retrieval.k": "много"}, {"paths.var": "x"}, {"retrieval.nope": 1}, {"retrieval": 1}]
)
def test_bad_settings_are_rejected(client: TestClient, values: dict) -> None:
    response = client.put("/admin/config", json={"values": values})
    assert response.status_code == 400 and client.get("/admin/config").json()["changes"] == []


def test_index_summary_and_trace(client: TestClient) -> None:
    info = client.get("/admin/index").json()
    assert info["index_ready"] and info["documents"] == 3 and "Разбор документов" in info["summary"]
    tid = client.post("/ask", json={"question": "Какой таймаут?"}).json()["trace_id"]
    trace = client.get(f"/admin/trace/{tid}").json()
    assert trace["trace_id"] == tid and trace["stages"]
    assert client.get("/admin/trace/нет-такого").status_code == 404
    assert client.get("/admin/report/../../etc").status_code == 404


def test_ui_talks_to_api_only(client: TestClient) -> None:
    pytest.importorskip("gradio")
    from inverum.client import ApiClient
    from inverum.ui import build_ui
    from inverum.ui.tabs import chat, settings

    api = ApiClient("http://test", transport=httpx.MockTransport(lambda r: _proxy(client, r)))
    blocks = build_ui(api)  # поля формы — из GET /admin/config
    assert blocks is not None

    data = api.ask("Какой таймаут?", external=False, top_k=3)
    text = chat.format_answer(data)
    assert "Источники" in text and "Статус: ответ" in text and len(chat.retrieved_rows(data)) == 3
    # номер источника — место в выдаче, тот же [n], что в тексте ответа
    ranks = {r["chunk_id"]: r["rank"] for r in data["retrieved"]}
    assert all(s["n"] == ranks[s["chunk_id"]] and f"- [{s['n']}] " in text for s in data["sources"])

    # внешние инструменты: что вызвано, что ушло наружу, дошло ли до ответа
    tools = chat.format_tools({"used": True, "status": "ok", "tools": [
        {"name": "wikipedia", "status": "disabled", "used": False, "detail": "модель не вызвала инструмент"},
        {"name": "cbr_rate", "status": "ok", "used": True, "args": {"currency": "CNY", "date": "2026-12-10"}},
    ]})  # fmt: skip
    assert tools[1] == "- wikipedia — не вызывался (модель не вызвала инструмент)"
    assert tools[2] == '- cbr_rate — использован в ответе · отправлено: `{"currency": "CNY", "date": "2026-12-10"}`'
    assert chat.format_tools({"used": False, "status": "disabled"}) == []  # инструменты не настроены

    # сбой LLM: причина от провайдера и что проверить; без сбоя — ничего
    error = {"kind": "auth", "reason": "HTTP 401: invalid key", "hint": "проверьте LLM_API_KEY"}
    assert chat.format_llm_error(error) == [
        "\n**Причина:** HTTP 401: invalid key",
        "*Что проверить:* проверьте LLM_API_KEY",
    ]
    assert chat.format_llm_error(None) == []

    # проверка LLM: FakeLLMClient отвечает — ok, время и ответ модели
    check = api.check_llm()
    assert check["ok"] is True and check["answered_by"] == "fake"
    assert settings.describe_llm_check(check).startswith("**LLM отвечает:**")
    failed = {"ok": False, "model": "m", "base_url": "u", "reason": "HTTP 401", "hint": "ключ"}
    assert "**Причина:** HTTP 401" in settings.describe_llm_check(failed)
    thinking = {"ok": True, "model": "m", "base_url": "u", "ms": 9, "reply": "", "finish_reason": "length"}
    assert "текст пустой" in settings.describe_llm_check(thinking)  # токены ушли на рассуждение

    fields = api.config()["fields"]
    values = [settings.to_ui(f) for f in fields]
    assert settings.changed(fields, values) == {}  # без правок — без изменений
    k = next(i for i, f in enumerate(fields) if f["key"] == "retrieval.k")
    values[k] = 4.0  # Number отдаёт float
    assert settings.changed(fields, values) == {"retrieval.k": 4}


def _proxy(client: TestClient, request: httpx.Request) -> httpx.Response:
    url = request.url.raw_path.decode()  # путь со строкой запроса (?path=…&count=false)
    r = client.request(request.method, url, content=request.content, headers=dict(request.headers))
    return httpx.Response(r.status_code, content=r.content, headers=r.headers)


def test_service_mounts_ui(tmp_path: Path, dataset: Path) -> None:
    pytest.importorskip("gradio")
    cfg = make_config(tmp_path, dataset)
    state = ServiceState(cfg, None, embedder=HashEmbedder(dim=512), trace_sink=MemoryTraceSink())
    assert TestClient(create_app(state)).get("/ui/").status_code == 200


def test_eval_runs_in_background_with_progress(tmp_path: Path, dataset: Path) -> None:
    import json
    import time

    rows = [{"id": f"Q{n}", "question": "Какой таймаут соединения?", "expected_doc_ids": ["Регламент шлюза"],
             "expected_status": "answered", "category": "single_hop"} for n in range(3)]  # fmt: skip
    questions = tmp_path / "q.jsonl"
    questions.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    cfg = make_config(tmp_path, dataset, serve={"ui": False}, eval={"questions": str(questions)})
    state = ServiceState(cfg, None, embedder=HashEmbedder(dim=512), llm=FakeLLMClient([GOOD] * 20))
    c = TestClient(create_app(state))
    assert c.get("/admin/eval").json() == {"state": "idle"}
    assert c.post("/admin/eval", json={"answers": True}).status_code == 400  # индекса ещё нет
    c.post("/index", json={})

    seen: list[tuple[str, int, int]] = []
    real = state.evaluate
    state.evaluate = lambda a, lbl, on_progress, rt, *stages: real(  # type: ignore[method-assign]
        a, lbl, lambda *p: (seen.append(p), on_progress(*p)), rt, *stages
    )
    assert c.post("/admin/eval", json={"answers": True, "label": "ui"}).status_code == 202
    for _ in range(100):
        job = c.get("/admin/eval").json()
        if job["state"] != "running":
            break
        time.sleep(0.1)
    assert job["state"] == "done" and job["result"]["answers"]["questions"] == 3, job
    stages = list(dict.fromkeys(stage for stage, _, _ in seen))
    assert stages == ["1/3 самопроверка", "2/3 поиск по вопросам", "3/3 ответы LLM"]
    assert ("3/3 ответы LLM", 3, 3) in seen and ("2/3 поиск по вопросам", 9, 9) in seen  # 3 вопроса × 3 поиска

    # этапы включаются по отдельности: только поиск по вопросам — один этап, без самопроверки и LLM
    seen.clear()
    body = {"self_check": False, "retrieval": True, "answers": False, "label": "only-retrieval"}
    assert c.post("/admin/eval", json=body).status_code == 202
    for _ in range(100):
        job = c.get("/admin/eval").json()
        if job["state"] != "running":
            break
        time.sleep(0.1)
    assert job["state"] == "done" and job["result"]["retrieval"] and not job["result"]["answers"], job
    assert list(dict.fromkeys(stage for stage, _, _ in seen)) == ["1/1 поиск по вопросам"]
    nothing = {"self_check": False, "retrieval": False, "answers": False}
    assert c.post("/admin/eval", json=nothing).status_code == 400  # ни одного этапа — ошибка, а не пустой прогон

    state.eval_job = {"state": "running"}  # вторая оценка, пока идёт первая, не запускается
    assert c.post("/admin/eval", json={"answers": False}).status_code == 409


def test_folders_lists_subfolders_and_counts_documents(client: TestClient, dataset: Path) -> None:
    (dataset / "вложенная").mkdir()
    (dataset / ".git").mkdir()  # скрытые не показываются
    view = client.get("/admin/folders").json()  # без path — текущая папка документов
    assert view["path"] == str(dataset.resolve()) and view["parent"] == str(dataset.resolve().parent)
    assert view["folders"] == ["вложенная", "Кадры"] and view["complete"]
    assert view["documents"] == 4  # файлы, которые возьмёт коннектор: без «~$временный.docx»; отбор — потом
    assert view["roots"]
    nested = client.get("/admin/folders", params={"path": str(dataset / "вложенная")}).json()
    assert nested["documents"] == 0 and nested["folders"] == []
    assert client.get("/admin/folders", params={"path": str(dataset / "нет")}).status_code == 404


def test_mounted_folder_selection_and_restart(dataset: Path, tmp_path: Path) -> None:
    cfg = make_config(tmp_path, dataset, serve={"ui": False, "restrict_folders": True})
    state = ServiceState.start(cfg)
    api = TestClient(create_app(state))
    root = api.get("/admin/folders").json()
    assert root["parent"] is None and root["roots"] == [str(dataset.resolve())]
    assert root["folders"] == ["Кадры"]
    assert api.get("/admin/folders", params={"path": "Кадры"}).json()["documents"] == 1
    assert api.get("/admin/folders", params={"path": ".."}).status_code == 404
    assert api.post("/admin/triage", json={"data_dir": str(tmp_path)}).status_code == 404
    assert api.post("/index", json={"data_dir": "../"}).status_code == 400
    assert not state.selection_path.exists()
    result = api.post("/index", json={"data_dir": "Кадры"}).json()
    assert result["documents_indexed"] == 1
    assert api.post("/index", json={"data_dir": "missing"}).status_code == 400
    restored = ServiceState.start(cfg)
    assert restored.runtime is not None
    assert restored.folder_view(None)["path"] == str((dataset / "Кадры").resolve())
    assert restored.runtime.documents == 1
    state.selection_path.write_text('{"folder": ".."}', encoding="utf-8")
    reset = ServiceState.start(cfg)
    assert reset.runtime is None and reset.folder_view(None)["path"] == str(dataset.resolve())


def test_mounted_folder_ignores_external_symlinks(dataset: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file.docx").touch()
    try:
        (dataset / "link").symlink_to(outside, target_is_directory=True)
        (dataset / "link.docx").symlink_to(outside / "file.docx")
    except OSError:
        pytest.skip("Создание символьных ссылок недоступно")
    cfg = make_config(tmp_path, dataset, serve={"restrict_folders": True})
    state = ServiceState(cfg)
    view = state.folder_view(None)
    assert "link" not in view["folders"] and view["documents"] == 4
    with pytest.raises(FileNotFoundError):
        state.folder_view("link")


def test_folder_count_stops_at_limit(dataset: Path) -> None:
    from inverum.ingest.connector import FsConnector

    connector = FsConnector(dataset, ["**/*.docx", "**/*.pdf"], ["**/~$*"])
    assert connector.count(1000) == (4, True)
    found, complete = connector.count(1)
    assert found <= 1 and not complete


def test_triage_endpoint_returns_report(client: TestClient, dataset: Path) -> None:
    r = client.post("/admin/triage", json={}).json()
    assert r["data_dir"] == str(dataset) and r["counts"]["keep"] == 3
    assert "Отбор документов" in r["summary"] and r["groups"] == [] and r["status_titles"]["keep"] == "в индекс"
    assert Path(r["report_dir"], "summary.md").exists() and not Path(r["report_dir"], "review").exists()
    assert client.post("/admin/triage", json={"data_dir": str(dataset / "нет")}).status_code == 404


def test_triage_tab_formats_report() -> None:
    pytest.importorskip("gradio")
    from inverum.ui.tabs import triage

    members = [{"path": "a.docx", "status": "quarantine", "size": 2048, "modified_at": "2026-12-01T10:00"},
               {"path": "b|1.docx", "status": "keep", "size": 10, "modified_at": "2026-12-02T10:00"}]  # fmt: skip
    pairs = [{"a": "a.docx", "b": "b|1.docx", "name_sim": 0.9}]
    group = {"group": "G001", "rule": "versions", "members": members, "pairs": pairs}
    text = triage.describe({"summary": "# Отбор документов x\n\n## Итог", "groups": [group], "elapsed_sec": 1.5,
                            "report_dir": "var/triage/x", "status_titles": {"quarantine": "карантин"}})  # fmt: skip
    assert "## Отбор документов x" in text and "### Итог" in text  # заголовки отчёта на уровень ниже
    assert "| a.docx | карантин | 2 КБ | 2026-12-01 |" in text and "b\\|1.docx" in text
    assert "| 0.90 | — |" in text  # сходство текста не посчитано


def test_folder_tree_lists_service_folders(client: TestClient, dataset: Path) -> None:
    """Дерево папок — стандартный FileExplorer, но подпапки ему отдаёт сервис (без подсчёта документов);
    «.» — пункт «выбрать саму папку», в выбранный путь не попадает."""
    pytest.importorskip("gradio")
    from gradio.components.file_explorer import FileExplorerData

    from inverum.client import ApiClient
    from inverum.ui import folder_picker

    assert client.get("/admin/folders", params={"count": "false"}).json()["documents"] is None
    api = ApiClient("http://test", transport=httpx.MockTransport(lambda r: _proxy(client, r)))
    tree = folder_picker.folder_tree(api)
    assert tree.server_fns == [tree.ls] and all(r["type"] == "folder" for r in tree.ls([]))  # верх — диски

    node = tree.postprocess(str(dataset.resolve())).root[0]  # путь -> узел, отмечен «.» внутри папки
    assert node[-1] == "." and folder_picker.join(node[:-1]) == str(dataset.resolve())
    assert [f["name"] for f in tree.ls(node[:-1])] == ["Кадры"]
    assert tree.ls([*node[:-1], "нет"]) == []  # папки нет — узел просто не раскрывается
    assert tree.preprocess(FileExplorerData(root=[node])) == str(dataset.resolve())
    assert tree.preprocess(FileExplorerData(root=[])) is None  # отметку сняли

    # корень — диск или разрешённый корень (serve.restrict_folders): он один сегмент узла
    assert folder_picker.split("D:\\docs\\HR", ["C:\\", "D:\\"]) == ["D:\\", "docs", "HR"]
    assert folder_picker.split("C:\\data\\docs\\HR", ["C:\\data\\docs"]) == ["C:\\data\\docs", "HR"]
    assert folder_picker.split("C:\\data\\docs", ["C:\\data\\docs"]) == ["C:\\data\\docs"]

    view = {"path": "D:\\docs", "parent": "D:\\", "folders": ["HR"], "roots": ["C:\\", "D:\\"], "documents": 5,
            "complete": True}  # fmt: skip
    assert "**5**" in folder_picker.describe(view)
    assert "не меньше 5" in folder_picker.describe({**view, "complete": False})
