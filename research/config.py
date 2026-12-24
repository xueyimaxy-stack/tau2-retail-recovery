"""Shared SiliconFlow settings for the three retail experiments."""
import getpass
import json
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results_siliconflow"
EXPLORATION_DIR = RESULTS_DIR / "exploration"
COMPARISON_DIR = RESULTS_DIR / "comparison"

DOMAIN = "retail"
NUM_EXPLORATION_TASKS = 114
NUM_COMPARISON_TASKS = 2
REPEATS = 1
SEED = 42
PERSONA_SEED = 300
STRATEGIES = ("baseline", "retry", "recovery")

API_BASE = "https://api.siliconflow.cn/v1"
MODEL = "openai/deepseek-ai/DeepSeek-V4.1-Flash"
LLM_ARGS = {"api_base": API_BASE, "temperature": 0.0}
JUDGE_ARGS = {**LLM_ARGS, "response_format": {"type": "json_object"}}


def read_key(values):
    key = values.get("SILICONFLOW_API_KEY")
    if not key:
        endpoint = values.get("OPENAI_BASE_URL") or values.get("OPENAI_API_BASE") or ""
        if endpoint.rstrip("/") == API_BASE:
            key = values.get("OPENAI_API_KEY")
    return (key or "").strip()


def configure_api():
    key = read_key(os.environ)
    for path in (PROJECT_DIR / ".env", PROJECT_DIR.parent / ".env"):
        if not key and path.is_file():
            key = read_key(dotenv_values(path, interpolate=False))
    if not key and sys.stdin.isatty():
        key = getpass.getpass("硅基流动 API Key（不回显，回车后产生 API 费用）：").strip()
    if not key:
        raise SystemExit("缺少 SILICONFLOW_API_KEY，未调用模型。请在终端运行或配置本地 .env。")
    os.environ["OPENAI_API_KEY"] = key
    os.environ["OPENAI_API_BASE"] = API_BASE
    os.environ["OPENAI_BASE_URL"] = API_BASE


def failed_baseline_tasks():
    ids = []
    for path in EXPLORATION_DIR.glob("retail_*_baseline.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        score = (payload["result"].get("reward_info") or {}).get("reward")
        if score == 0:
            ids.append(int(payload["metadata"]["task_id"]))
    return sorted(ids)
