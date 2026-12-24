"""Shared tau2 runner, serialization, and result helpers."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

from tau2.data_model.simulation import TextRunConfig
from tau2.registry import registry
from tau2.runner import get_tasks, run_single_task
from agents import create_baseline_agent, create_retry_agent, create_recovery_agent, create_guarded_agent
from config import MODEL, LLM_ARGS, JUDGE_ARGS, PERSONA_SEED, API_BASE, configure_api
from tau2.evaluator import evaluator_nl_assertions as nl_judge

FACTORIES = {
    "baseline": create_baseline_agent,
    "retry": create_retry_agent,
    "recovery": create_recovery_agent,
    "guarded": create_guarded_agent,
}


def register_agents():
    configure_api()
    for name, factory in FACTORIES.items():
        registry.register_agent_factory(factory, f"research_{name}")


def make_run_config(domain: str, strategy: str) -> TextRunConfig:
    nl_judge.DEFAULT_LLM_NL_ASSERTIONS = MODEL
    nl_judge.DEFAULT_LLM_NL_ASSERTIONS_ARGS = JUDGE_ARGS.copy()
    return TextRunConfig(
        domain=domain,
        agent=f"research_{strategy}",
        llm_agent=MODEL,
        llm_user=MODEL,
        llm_args_agent=LLM_ARGS.copy(),
        llm_args_user=LLM_ARGS.copy(),
        communicate_scoring={"judge": {"model": MODEL, "model_args": JUDGE_ARGS.copy()}},
        seed=PERSONA_SEED,
        language="en",
        max_concurrency=1,
    )


def jsonable(value: Any):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict"):
        return value.dict()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return str(value)


def task_id_of(task):
    return str(getattr(task, "id", getattr(task, "task_id", "unknown")))


def select_tasks(domain: str, limit: int):
    return get_tasks(domain, num_tasks=limit)


def save_result(result, path: Path, metadata: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        **metadata, "api_base": API_BASE, "judge_model": MODEL,
        "temperature": LLM_ARGS["temperature"], "judge_args": JUDGE_ARGS,
        "persona_seed": PERSONA_SEED,
    }
    payload = {"metadata": metadata, "result": jsonable(result)}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
