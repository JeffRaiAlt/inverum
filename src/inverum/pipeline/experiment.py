"""Эксперимент: оценка на готовом build, артефакты в ``var/experiments/<exp_id>/``,
строка в журнале ``var/registry/experiments.jsonl`` (artifacts_and_logging §3.4–3.5)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inverum.core.config import EVAL_SECTIONS, RUNTIME_SECTIONS, AppConfig, to_toml
from inverum.core.errors import ConfigError
from inverum.core.hashing import sha256_file, stable_hash
from inverum.core.observability import JsonlTraceSink, bind_context, get_logger, log_to_file, traced, utc_now
from inverum.eval.evaluator import EvalResult, Evaluator
from inverum.eval.report import write_results
from inverum.pipeline import contract_eval, factory
from inverum.pipeline.artifacts import BuildPaths, environment, write_json
from inverum.pipeline.runtime import Runtime

log = get_logger(__name__)
OnProgress = Callable[[str, int, int], None]  # (этап «2/3 поиск», сделано шагов этапа, всего шагов этапа)


class _Stages:
    """Ход оценки по этапам: число шагов каждого этапа известно заранее (вопросы × поиски, вопросы для LLM)."""

    def __init__(self, plan: list[tuple[str, int]], on_progress: OnProgress | None) -> None:
        self.plan = [(name, total) for name, total in plan if total]
        self.on_progress = on_progress

    def tick(self, name: str) -> Callable[[], None]:
        index = next((i for i, (n, _) in enumerate(self.plan, 1) if n == name), 0)
        total = dict(self.plan).get(name, 0)
        label = f"{index}/{len(self.plan)} {name}"
        done = 0

        def step() -> None:
            nonlocal done
            done += 1
            if self.on_progress:
                self.on_progress(label, min(done, total), total)

        if self.on_progress and total:
            self.on_progress(label, 0, total)
        return step


@dataclass(frozen=True)
class ExperimentResult:
    exp_id: str
    root: Path
    metrics: dict[str, Any]


def _exp_dir(base: Path, exp_id: str) -> tuple[str, Path]:
    """Повторный прогон не перезаписывает прошлый: суффикс -r2, -r3 (так меряется недетерминизм LLM)."""
    candidate, n = exp_id, 1
    while (base / candidate).exists():
        n += 1
        candidate = f"{exp_id}-r{n}"
    return candidate, base / candidate


@traced
def run_experiment(
    cfg: AppConfig,
    paths: BuildPaths,
    label: str | None = None,
    with_answers: bool = True,
    on_progress: OnProgress | None = None,
    with_self_check: bool = True,
    with_retrieval: bool = True,
    **runtime_kwargs: Any,
) -> ExperimentResult:
    """Этапы оценки включаются по отдельности: ``with_self_check`` — самопроверка индекса (текст фрагмента ищет
    сам фрагмент), ``with_retrieval`` — поиск по вопросам golden dataset, ``with_answers`` — ответы LLM.
    ``on_progress`` получает ход оценки по этапам — для индикатора в интерфейсе."""
    golden = cfg.eval.questions
    if golden is not None and not golden.exists():
        raise ConfigError(f"файл вопросов не найден: {golden}")
    prompt_hash = stable_hash(sorted(p.read_text(encoding="utf-8") for p in cfg.answer.prompt.glob("*.j2")))
    base_id = stable_hash(
        {
            "build": paths.build_id,
            "runtime": cfg.group(RUNTIME_SECTIONS),
            "eval": cfg.group(EVAL_SECTIONS),
            "questions": sha256_file(golden) if golden else None,
            "prompt": prompt_hash,
            "answers": with_answers,
            "self_check": with_self_check,  # другой набор этапов — другой эксперимент, а не повтор того же
            "retrieval": with_retrieval,
        }
    )
    exp_id, root = _exp_dir(cfg.experiments_dir(), base_id)
    root.mkdir(parents=True)

    with log_to_file(root / "logs" / "app.jsonl"), bind_context(exp_id=exp_id, build_id=paths.build_id):
        runtime = Runtime(cfg, paths, trace_sink=JsonlTraceSink(root / "traces.jsonl"), **runtime_kwargs)
        chunks = list(runtime.chunks.values())
        # какие поиски сравнивать: eval.retrievers; rerank есть, только если reranker включён
        retrievers = {name: runtime.retrievers[name] for name in cfg.eval.retrievers if name in runtime.retrievers}
        evaluator = Evaluator(retrievers, chunks)
        result = EvalResult()
        questions = contract_eval.load_questions(golden) if golden else []
        run_answers = with_answers and cfg.eval.answers
        if run_answers and questions and not runtime.llm.health():
            run_answers = False
            result.metrics["answers_skipped"] = f"LLM недоступна: {cfg.llm.base_url}"
            log.warning("answers_skipped", reason="llm_unavailable", base_url=cfg.llm.base_url)
        elif not run_answers and questions:
            result.metrics["answers_skipped"] = "отключено (--no-answers или eval.answers=false)"
        n_retrievers = len(retrievers)
        self_check = with_self_check and cfg.eval.self_check_sample > 0
        stages = _Stages(
            [
                ("самопроверка", min(cfg.eval.self_check_sample, len(runtime.chunks)) * n_retrievers * self_check),
                ("поиск по вопросам", sum(1 for q in questions if q.expected_doc_ids) * n_retrievers * with_retrieval),
                ("ответы LLM", len(questions) * run_answers),
            ],
            on_progress,
        )
        if self_check:
            evaluator.chunk_self(cfg.eval.self_check_sample, cfg.seed, result, stages.tick("самопроверка"))
        if questions:
            evidence, quote_problems = contract_eval.resolve_quotes(questions, chunks)
            parser = factory.make_hint_parser(cfg)
            places, place_problems = contract_eval.resolve_places(questions, chunks, parser)
            result.metrics["questions_problems"] = (
                contract_eval.check_questions(questions, chunks) + place_problems + quote_problems
            )
            if with_retrieval:
                tick = stages.tick("поиск по вопросам")
                contract_eval.retrieval(questions, retrievers, result, tick, evidence=evidence, places=places,
                                        ks=cfg.eval.ks, mrr_k=cfg.eval.mrr_k)  # fmt: skip
            if run_answers:
                (root / "results").mkdir(parents=True, exist_ok=True)
                contract_eval.answers(questions, runtime, cfg, root / "results" / "run.jsonl", result,
                                      stages.tick("ответы LLM"), places=places)  # fmt: skip
        if not questions:
            result.metrics["no_questions"] = "нет вопросов (eval.questions): только самопроверка"

        header = {
            "run_name": cfg.run_name,
            "config_files": cfg.files,  # из каких файлов собран конфиг: наследник и его родители
            "exp_id": exp_id,
            "build_id": paths.build_id,
            "label": label,
            "questions": f"{golden.name}@{sha256_file(golden)[:8]}" if golden else None,
            "llm": f"{cfg.llm.model} @ {cfg.llm.base_url}",
            "prompt": str(cfg.answer.prompt),
        }
        write_results(result, root / "results", header)
        (root / "config.runtime.resolved.toml").write_text(
            to_toml({**cfg.group(RUNTIME_SECTIONS), **cfg.group(EVAL_SECTIONS)}), encoding="utf-8"
        )
        write_json(root / "experiment_manifest.json", {**header, "ts": utc_now(), "environment": environment()})
        _append_registry(cfg, header, result)
        log.info("experiment_done", exp_id=exp_id, results=str(root / "results"))
    return ExperimentResult(exp_id, root, result.metrics)


def _append_registry(cfg: AppConfig, header: dict[str, Any], result: EvalResult) -> None:
    flat: dict[str, Any] = {}
    for name, row in result.metrics.get("retrieval", {}).get("by_retriever", {}).items():
        for metric, value in row.items():
            flat[f"{name}.{metric}"] = value
    for name, row in result.metrics.get("retrieval_docs", {}).get("by_retriever", {}).items():
        for metric, value in row.items():
            flat[f"docs.{name}.{metric}"] = value
    answers = result.metrics.get("answers", {})
    for key in ("correct_refusal_rate", "false_refusal_rate", "valid_citations_rate"):
        if key in answers:
            flat[key] = answers[key]
    contract = result.metrics.get("contract_answers") or {}
    if contract.get("status_agreement") is not None:
        flat["status_agreement"] = contract["status_agreement"]  # совпадение статуса ответа с эталоном
    registry = cfg.paths.var / "registry" / "experiments.jsonl"
    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": utc_now(), **header, "metrics": flat}, ensure_ascii=False) + "\n")
