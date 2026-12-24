"""Reduce the team's raw retail exports to a minimal, outcome-independent replay file."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from tau2.domains.retail.environment import get_tasks_split

ROOT = Path(__file__).resolve().parent
TOOLS = {"get_order_details", "modify_pending_order_address"}


def reduce_record(path, partition):
    raw = path.read_bytes()
    export = json.loads(raw)
    meta, row = export["metadata"], export["result"]
    task = row["task_id"]
    assert meta["task_id"] == task and meta["strategy"] == "baseline"
    assert meta["seed"] == row["seed"] == 42
    assert meta["agent_model"] == meta["user_model"] == "openai/deepseek-ai/DeepSeek-V4.1-Flash"
    assert path.name == f"retail_{task}_baseline.json"
    score = row["reward_info"]
    messages = row["messages"]
    calls = [call for msg in messages if msg["role"] == "assistant" for call in msg.get("tool_calls") or []]
    returns = {msg["id"]: msg for msg in messages if msg["role"] == "tool"}
    errors, selected = [], {}
    for index, call in enumerate(calls):
        response = returns.get(call["id"])
        if response and response.get("error"):
            following = calls[index + 1] if index + 1 < len(calls) else None
            errors.append({
                "operation": call["name"], "error": response["content"],
                "next": following["name"] if following else None,
                "exact_repeat": following is not None and all(call[key] == following[key] for key in ("name", "arguments")),
            })
        if call["name"] in TOOLS and call["name"] not in selected:
            selected[call["name"]] = call["arguments"]
    return {
        "task": task, "partition": partition, "source_sha256": hashlib.sha256(raw).hexdigest(),
        "date": row["start_time"][:10], "model": meta["agent_model"], "seed": row["seed"],
        "reward": score["reward"], "breakdown": score["reward_breakdown"],
        "unmet": [entry["nl_assertion"] for entry in score.get("nl_assertions") or [] if not entry["met"]],
        "calls": len(calls), "errors": errors, "first": selected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "inputs" / "archive.json")
    args = parser.parse_args()
    splits = get_tasks_split()
    records = []
    for path in args.source.glob("retail_*_baseline.json"):
        match = re.fullmatch(r"retail_(\d+)_baseline\.json", path.name)
        if match:
            partition = "test" if match[1] in splits["test"] else "train"
            records.append(reduce_record(path, partition))
    assert len(records) == len(splits["base"]) == 114
    assert {record["task"] for record in records} == set(splits["base"])
    records.sort(key=lambda item: int(item["task"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Archived trajectories:", len(records), "successes:", sum(record["reward"] for record in records))


if __name__ == "__main__":
    main()
