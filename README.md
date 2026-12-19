# inverum

![inverum](docs/presentation/Логотип.png)

**у каждого ответа есть основание.**

Поиск по документам Word и PDF и ответ с проверяемыми ссылками на источник. Если фактов не хватает, система отказывается отвечать. Датасет меняется только конфигом, без правок кода.

Сейчас реализован **MVP** ([docs/mvp.md](docs/mvp.md)) и внешний интерфейс по **единому контракту проверки** ([docs/contract.md](docs/contract.md)). План развития — [docs/roadmap.md](docs/roadmap.md), карта документации — [docs/README.md](docs/README.md).

**Сценарии работы командами** — от первого запуска до разбора плохого ответа: [docs/quick_start.md](docs/quick_start.md).

## Установка

Нужен Python 3.11+ и [uv](https://docs.astral.sh/uv/). uv — менеджер окружения: он ставит зависимости ровно по `uv.lock`.

```shell
uv sync --extra ui
```

`uv sync` создаёт `.venv` и ставит туда приложение с зависимостями; `--extra ui` добавляет интерфейс `/ui` (Gradio). Дальше команды запускаются через `uv run inverum …` в любой ОС и оболочке. Можно и активировать окружение — `.venv\Scripts\activate` в Windows, `source .venv/bin/activate` в Linux и macOS — и вызывать просто `inverum …`. Подробно — [docs/quick_start.md §0](docs/quick_start.md#0-подготовка).

Модель эмбеддингов (`intfloat/multilingual-e5-small`, около 470 МБ) при необходимости скачивается в `models/`. Чтобы загружать модель только из локальных файлов, добавьте `local_files_only = true` в существующую секцию `[embedding]` вашего TOML. Если нужных файлов нет в кэше, загрузка модели завершится ошибкой. Менять сборку индекса при переключении этой настройки не нужно.

Для одного запуска можно указать `--set embedding.local_files_only=true`. Чтобы запретить все обращения библиотек Hugging Face к Hub в процессе, задайте `HF_HUB_OFFLINE=1`.

## Запуск по контракту проверки

Скопируйте `.env.example` в `.env` и поправьте нужное: `DATA_DIR`, `INDEX_DIR`, `PORT`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `MODELS_DIR`. Внешние источники (Википедия) настраиваются в `[external]` конфига, переменных `EXTERNAL_*` нет. Затем:

```shell
uv run inverum serve                             # остановка — Ctrl+C
```

Сервис стартует без индекса (`GET /health` → `index_ready: false`), затем `POST /index` строит индекс по `DATA_DIR` или по `data_dir` из тела запроса. `POST /ask {"question", "mode", "top_k"}` отвечает по схеме контракта. Swagger — `http://127.0.0.1:8000/docs`, интерфейс (чат и администрирование) — `http://127.0.0.1:8000/ui`. Запросы из терминала: `uv run inverum api health`, `… api index`, `… api ask "вопрос"`. Ресурсы: CPU, GPU не нужен; LLM — внешняя, через OpenAI-совместимый API. Подробно, с замерами и отступлениями от буквы контракта — [docs/contract.md](docs/contract.md).

## Быстрый старт

Готовые сценарии — последовательности команд от начала до результата: [docs/quick_start.md](docs/quick_start.md). Самый короткий путь на Dataset A:

```shell
uv run inverum build
uv run inverum ask "В какой срок организация рассматривает запрос субъекта персональных данных?"
```

Команды берут `configs/inverum.toml`: в нём все настройки с подписями. Поверх toml накладываются переменные окружения и `.env`, поверх них — `--set ключ=значение` на один запуск. Опечатка в ключе — ошибка, а не тихое значение по умолчанию. Сохранённые сочетания настроек — наследники основного конфига (`extends`), выбираются `-c имя`, например `inverum eval -c fast-eval` ([cli.md](docs/cli.md#конфиги-наследники)).

**Свои документы.** DOCX и PDF, подпапки допускаются. Копировать в проект не нужно, достаточно указать папку: `DATA_DIR` или `--set source.root=<папка>`. Если есть вопросы с ответами, оценка идёт по golden dataset в формате контракта, параметр `eval.questions`:

```json
{"id": "QA-07", "question": "…", "mode": "local_only", "expected_doc_ids": ["A-PDN-002"], "expected_status": "answered",
 "category": "single_hop", "reference_answer": "…", "evidence_hint": "п. 1", "evidence_quote": "Срок рассмотрения – 10 рабочих дней"}
```

Метрики считаются в целом и по категориям, эталонный ответ показывается в HTML-отчёте рядом с ответом системы. Необязательное поле `evidence_quote` — дословный текст из документа: с ним поиск оценивается до фрагмента, а не только до документа ([contract.md](docs/contract.md) §5).

## Отбор документов

Перед разбором `build` отбрасывает точные копии и мусор, а группы похожих версий одного документа откладывает в карантин до ручного решения. Исходная папка не меняется. Правила — `configs/triage_rules.toml`, ручные решения — `configs/triage_decisions.toml`, образцы обоих — рядом, `*-example.toml`. Если файла правил нет, действуют правила по умолчанию: временные файлы и точные копии. Подробно — [docs/triage.md](docs/triage.md).

```shell
uv run inverum triage
```

## LLM

LLM подключается по OpenAI-совместимому API: Ollama, vLLM, llama.cpp или корпоративный шлюз. Адрес и модель задаются в секции `[llm]`. Адрес и модель можно задать и переменными `LLM_BASE_URL`, `LLM_MODEL`. Ключ, если он нужен, берётся только из переменной окружения `LLM_API_KEY`. Например, для Ollama:

```shell
ollama pull qwen3.5:9b
```

Если LLM недоступна, `inverum ask` и `/ask` не падают: они отвечают со статусом `degraded` и показывают найденные фрагменты. Оценка в этом случае пропускает метрики ответов.

## Команды

| Команда | Что делает |
|---|---|
| `inverum triage` | предварительный отбор без индексации: дубли, мусор, группы похожих версий → `var/triage/<id>/` (отчёт, копии групп, заготовка решений); `--no-copy` — только отчёт |
| `inverum build` | отбор и разбор документов → корпус → индексы в `var/builds/<build_id>/`. Если входы не изменились, сообщает «уже существует» |
| `inverum search` | гибридный поиск (BM25 + dense, RRF) без LLM; `--retriever bm25\|dense` — один ретривер |
| `inverum ask` | ответ со ссылками `[n]` или отказ; `--external` — дополнить Википедией |
| `inverum eval` | BM25 vs dense vs hybrid (Hit@1/3/5, MRR@10), самопроверка `chunk_self`, доли отказов и валидных ссылок → данные в `var/experiments/<exp_id>/results/`; в консоль — краткий итог |
| `inverum eval --questions <файл>` | то же плюс вопросы в формате контракта: HitRate@5 / Recall@5 по `doc_id` и `results/run.jsonl` по схеме `POST /ask` |
| `inverum report [exp_id\|папка]` | HTML-страница эксперимента из его данных → `results/report.html`; без аргумента — последний эксперимент; `--open` — открыть в браузере |
| `inverum experiments` | журнал оценок: метка, exp_id, build, метрики — прогоны рядом |
| `inverum trace [trace_id]` | стадии запроса: что нашлось, что ушло в LLM, почему такой статус; без аргумента — последний запрос |
| `inverum serve` | HTTP-сервис и интерфейс `/ui` |
| `inverum api health\|index\|ask\|search\|ready\|set` | запросы к запущенному сервису, ответ — JSON |
| `inverum inspect --doc <часть пути>` | блоки и фрагменты документа из build — ручной контроль разбора |

Все параметры, примеры и выходные файлы — [docs/cli.md](docs/cli.md).

Без `--build` команды берут build, который соответствует текущему конфигу и датасету.

При запуске команды печатают в stderr состав подключённых компонентов: конфиг и ключи `--set`, build (дата, папка датасета, число документов), ретриверы, модель эмбеддингов, LLM, промпт. Параметры вроде `k` или температуры не выводятся. Так сразу видно, что запуск идёт не с тем конфигом или не с тем build. На вывод результатов в файл (`> out.txt`) сводка не влияет.

Использование из Python:

```python
from pathlib import Path
from inverum.core.config import load_config
from inverum.pipeline.runtime import open_runtime

rt = open_runtime(load_config(Path("configs/inverum.toml")))
rt.retrieve("минимальная длина пароля", k=4)   # [(Chunk, score), …]
rt.planner.ask("Как часто менять пароль?")     # Answer со ссылками или отказом
```

## Артефакты и логи

```
var/builds/<build_id>/       build_manifest.json, corpus/{documents,chunks}.jsonl, index/,
                             ingest_report.json, ingest_trace.jsonl, checks/corpus_checks.json, logs/build.jsonl
var/experiments/<exp_id>/    results/{metrics.json,per_query.jsonl,answers.jsonl,report.html}, traces.jsonl, logs/
var/registry/experiments.jsonl  журнал экспериментов (строка на прогон)
var/logs/app/app.jsonl       технический лог (JSON)
var/logs/traces/traces.jsonl логический трейс каждого запроса: что нашлось, что ушло в LLM, почему такой статус
var/logs/external_audit.jsonl  что отправлено во внешний источник
```

Каждый ответ содержит `trace_id`. Трейс запроса:

```shell
uv run inverum trace <trace_id>                  # стадии и итог; --json — запись целиком
```

Тексты вопросов и ответов попадают в трейсы, только когда `logging.log_payloads = true`. Иначе вместо них пишется хэш.

## Тесты

```shell
uv run pytest
```

Тесты работают без сети и моделей: документы генерируются в тестах, вместо модели используется `HashEmbedder`, вместо LLM — `FakeLLMClient`.
