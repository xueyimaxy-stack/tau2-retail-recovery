"""Aggregate saved tau2 trajectories into CSV and JSON summaries."""
from __future__ import annotations
import csv, json
from config import RESULTS_DIR


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else default


def _reward(result):
    info = _get(result, "reward_info", {}) or {}
    value = _get(info, "reward")
    if value is None:
        value = _get(result, "reward")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _message_metrics(messages):
    tool_errors = tool_calls = prompt_tokens = completion_tokens = total_tokens = 0
    for msg in messages if isinstance(messages, list) else []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).lower()
        if role == "tool":
            err = msg.get("error")
            status = msg.get("execution_status")
            status = status.get("value") if isinstance(status, dict) else status
            if err not in (None, False, "", 0) or str(status).lower() in {"error", "failed", "failure"}:
                tool_errors += 1
        if role == "assistant" and msg.get("tool_calls"):
            tool_calls += len(msg["tool_calls"])
        usage = msg.get("usage") or {}
        if isinstance(usage, dict):
            prompt_tokens += int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
            completion_tokens += int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
            total_tokens += int(usage.get("total_tokens", 0) or 0)
    if total_tokens == 0:
        total_tokens = prompt_tokens + completion_tokens
    return tool_errors, tool_calls, prompt_tokens, completion_tokens, total_tokens


def main():
    rows = []
    for path in sorted(RESULTS_DIR.rglob("*.json")):
        if path.name == "summary.json":
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        meta = payload.get("metadata", {})
        result = payload.get("result", {})
        if not meta.get("strategy") or not result or path.stem.endswith("_old"):
            continue
        messages = _get(result, "messages", []) or []
        errors, calls, prompt, completion, total = _message_metrics(messages)
        reward = _reward(result)
        rows.append({
            "file": str(path.relative_to(RESULTS_DIR)),
            "phase": meta.get("phase"), "domain": meta.get("domain"),
            "task_id": meta.get("task_id"), "strategy": meta.get("strategy"),
            "repeat": meta.get("repeat"), "seed": meta.get("seed"),
            "reward": reward, "success": int(reward >= 1.0) if reward is not None else "",
            "tool_errors": errors, "tool_calls": calls,
            # Descriptive only; not a causal recovery-rate measure.
            "error_recovery_observed": int(errors > 0 and reward is not None and reward >= 1.0),
            "message_count": len(messages), "prompt_tokens": prompt,
            "completion_tokens": completion, "total_tokens": total,
        })
    fields = list(rows[0].keys()) if rows else ["file", "phase", "domain", "task_id", "strategy", "repeat", "seed", "reward", "success", "tool_errors", "tool_calls", "error_recovery_observed", "message_count", "prompt_tokens", "completion_tokens", "total_tokens"]
    out = RESULTS_DIR / "summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    grouped = {}
    for row in rows:
        if row["phase"] == "comparison":
            grouped.setdefault(row["strategy"] or "unknown", []).append(row)
    summary = {}
    for strategy, data in grouped.items():
        valid = [r for r in data if isinstance(r["reward"], (int, float))]
        summary[strategy] = {
            "runs": len(data),
            "mean_reward": sum(r["reward"] for r in valid) / len(valid) if valid else None,
            "task_success_rate": sum(r["success"] for r in valid) / len(valid) if valid else None,
            "mean_tool_errors": sum(r["tool_errors"] for r in data) / len(data),
            "mean_tool_calls": sum(r["tool_calls"] for r in data) / len(data),
            "mean_total_tokens": sum(r["total_tokens"] for r in data) / len(data),
        }
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps({"runs": len(rows), "comparison_by_strategy": summary}, indent=2), encoding="utf-8"
    )
    print(f"Processed {len(rows)} run(s).\nCSV: {out}\nJSON: {RESULTS_DIR / 'summary.json'}")
    if summary:
        print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
