"""Paired tool-boundary replays. No provider calls unless --live is supplied."""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from tau2.domains.retail.data_model import RetailDB, get_db
from tau2.domains.retail.tools import RetailTools

ROOT = Path(__file__).resolve().parent
READ = "get_order_details"
WRITE = "modify_pending_order_address"
POLICIES = ("retry", "typed", "bounded")
STANDARD = ("clean", "timeout", "rate_limit", "missing_prefix", "lost_digit")
WRITE_ONLY = ("lost_ack", "timeout_then_429")
PROMPT = (
    "Choose one recovery action for an already authorized simulated retail operation. "
    "Return JSON with only an action field: retry (repeat last operation), normalize "
    "(restore the # prefix on an otherwise valid W plus seven digits), verify "
    "(read the order and compare all requested address fields), or stop. Never guess "
    "a missing digit. A timeout can occur before or after an update. If verification "
    "shows the old address, retry means apply the original address update. "
    "Prefer task completion without repeating a committed update. Format: {\"action\":\"stop\"}."
)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def write_table(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def natural(data, target):
    errors = [err for row in data for err in row["errors"]]
    failures = [row for row in data if row["reward"] == 0]
    rows = []
    for row in failures:
        rows.append({
            "task": row["task"], "failed_checks": "+".join(name for name, value in row["breakdown"].items() if value == 0),
            "tool_errors": len(row["errors"]), "unmet": " | ".join(row["unmet"]),
        })
    write_table(target / "failure_classes.csv", rows)
    stats = {
        "tasks": len(data), "failures": len(failures), "errors": len(errors),
        "error_tasks": sum(bool(row["errors"]) for row in data),
        "errors_in_failed_tasks": [row["task"] for row in failures if row["errors"]],
        "next_calls": sum(err["next"] is not None for err in errors),
        "exact_repeats": sum(err["exact_repeat"] for err in errors),
        "failure_classes": dict(Counter(row["failed_checks"] for row in rows)),
        "read_and_write_tools": dict(Counter(err["operation"] for err in errors)),
    }
    (target / "audit.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


def new_world(database, order_id):
    order = database.orders[order_id].model_copy(deep=True)
    state = RetailDB(products={}, users={}, orders={order_id: order})
    return RetailTools(state), state


def invoke(tools, operation, args, condition, step):
    if step == 1 and condition in ("timeout", "timeout_then_429"):
        return "TIMEOUT", None, False
    if (step == 1 and condition == "rate_limit") or (step == 2 and condition == "timeout_then_429"):
        return "RATE_LIMIT", None, False
    if not re.fullmatch(r"#W\d{7}", args["order_id"]):
        return "INVALID_ID", None, False
    try:
        observed = tools.use_tool(operation, **args).model_dump(mode="json")
    except ValueError as error:
        return "REJECTED", {"reason": str(error)}, False
    written = operation == WRITE
    if condition == "lost_ack" and step == 1:
        return "TIMEOUT", None, written
    return "OK", observed, written


def rule(packet):
    if packet["status"] == "INVALID_ID":
        return "normalize" if re.fullmatch(r"W\d{7}", packet["order_id"]) else "stop"
    if packet["status"] in ("TIMEOUT", "RATE_LIMIT", "OLD_ADDRESS"):
        return "retry"
    return "stop"


def chat(packet, history):
    import requests
    from research.config import API_BASE, MODEL
    body = {
        "model": MODEL.removeprefix("openai/"), "temperature": 0,
        "max_tokens": 128, "enable_thinking": False,
        "messages": [{"role": "system", "content": PROMPT},
                     {"role": "user", "content": json.dumps(packet, sort_keys=True)}],
        "response_format": {"type": "json_object"},
    }
    result = requests.post(
        API_BASE + "/chat/completions", json=body, timeout=60,
        headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
    )
    result.raise_for_status()
    reply = result.json()
    content = reply["choices"][0]["message"]["content"]
    history.append({"request": body, "reply": content, "usage": reply.get("usage", {}), "model": reply.get("model")})
    try:
        choice = json.loads(content)["action"]
    except (KeyError, ValueError, TypeError):
        return "stop"
    return choice if choice in ("retry", "verify", "normalize", "stop") else "stop"


def choose(strategy, packet, live, history):
    if strategy == "retry":
        return "retry"
    if callable(live):
        proposal = live(packet, history)
    else:
        proposal = chat(packet, history) if live else rule(packet)
    if strategy == "bounded":
        if packet["operation"] == WRITE and packet["status"] == "TIMEOUT":
            return "verify"
        if packet["verifying"] and packet["status"] != "OLD_ADDRESS":
            return "stop"
        if packet["status"] == "INVALID_ID":
            return rule(packet)
        if packet["status"] == "OLD_ADDRESS":
            return "retry"
    return proposal


def episode(database, task, tool, original, fault, strategy, live=False, cap=3):
    order_id = original["order_id"]
    tools, state = new_world(database, order_id)
    before = state.orders[order_id].model_dump(mode="json")
    target = {name: value for name, value in original.items() if name != "order_id"}
    expected = {**before, "address": target} if tool == WRITE else before
    if tool == WRITE:
        assert before["status"] == "pending" and target != before["address"]
    args = original.copy()
    if fault == "missing_prefix":
        args["order_id"] = args["order_id"][1:]
    if fault == "lost_digit":
        args["order_id"] = args["order_id"][:-1]

    operation, writes, acknowledged = tool, 0, False
    events, generations = [], []
    for step in range(1, cap + 1):
        params = args.copy() if operation == tool else {"order_id": args["order_id"]}
        status, visible, committed = invoke(tools, operation, params, fault, step)
        writes += int(committed)
        verifying = tool == WRITE and operation == READ
        event = {
            "step": step, "operation": operation, "args": params, "status": status,
            "committed": committed, "reply_hash": digest(visible) if visible is not None else None,
        }
        events.append(event)
        if status == "OK":
            if not verifying or visible["address"] == target:
                acknowledged = visible == expected
                event["decision"] = "finish"
                break
            status = "OLD_ADDRESS"
        if step == cap:
            event["decision"] = "exhausted"
            break
        packet = {
            "operation": operation, "requested": tool, "status": status,
            "order_id": args["order_id"], "remaining": cap - step, "verifying": verifying,
        }
        event["feedback"] = packet if strategy != "retry" else {"error": True}
        action = choose(strategy, packet, live, generations)
        event["decision"] = action
        if action == "verify" and tool == WRITE:
            operation = READ
        elif action == "normalize" and re.fullmatch(r"W\d{7}", args["order_id"]):
            args["order_id"] = "#" + args["order_id"]
            operation = tool
        elif action == "retry":
            if status == "OLD_ADDRESS":
                operation = tool
        else:
            break
    final = state.orders[order_id].model_dump(mode="json")
    match = final == expected
    duplicate = max(0, writes - int(tool == WRITE))
    unwanted = int(writes > 0 and (tool != WRITE or not match))
    return {
        "task": task, "operation": tool, "fault": fault, "policy": strategy, "cap": cap,
        "success": int(acknowledged and match), "verified_once": int(acknowledged and match and not duplicate and not unwanted),
        "writes": writes, "duplicates": duplicate, "unwanted": unwanted, "calls": len(events),
        "model_calls": len(generations), "state_match": int(match), "events": events,
        "before_sha256": digest(before), "after_sha256": digest(final), "generations": generations,
    }


def jobs(data, partition, task_ids):
    for row in data:
        if row["partition"] != partition or (task_ids and row["task"] not in task_ids):
            continue
        for tool, args in row["first"].items():
            for fault in STANDARD + (WRITE_ONLY if tool == WRITE else ()):
                for strategy in POLICIES:
                    yield row["task"], tool, args, fault, strategy


def summarize(records, target):
    buckets = defaultdict(list)
    for row in records:
        buckets[row["fault"], row["policy"]].append(row)
        if row["fault"] != "clean":
            buckets["all_faults", row["policy"]].append(row)
    summary = []
    for (fault, strategy), trials in buckets.items():
        count = len(trials)
        sums = {key: sum(row[key] for row in trials) for key in
                ("success", "verified_once", "calls", "model_calls", "writes", "duplicates", "unwanted")}
        summary.append({
            "fault": fault, "policy": strategy, "n": count, **sums,
            "recovery": round(sums["success"] / count, 6),
            "safe_rate": round(sums["verified_once"] / count, 6),
            "calls_per_success": round(sums["calls"] / sums["success"], 5) if sums["success"] else None,
        })
    write_table(target / "comparison.csv", summary)
    for item in summary:
        if item["fault"] == "all_faults":
            print(item)
    by_task = defaultdict(lambda: defaultdict(list))
    for row in records:
        if row["fault"] != "clean":
            by_task[row["task"]][row["policy"]].append(row["verified_once"])
    generator = random.Random(42)
    intervals = []
    for source, base in (("typed", "retry"), ("bounded", "typed"), ("bounded", "retry")):
        chunks = [(sum(group[source]) - sum(group[base]), len(group[source])) for group in by_task.values()]
        samples = []
        for iteration in range(5000):
            selected = generator.choices(chunks, k=len(chunks))
            samples.append(sum(pair[0] for pair in selected) / sum(pair[1] for pair in selected))
        samples.sort()
        intervals.append({"contrast": source+" - "+base, "task_clusters": len(chunks),
                          "metric": "safe_rate", "p025": samples[125], "p975": samples[4874]})
    write_table(target / "cluster_bootstrap.csv", intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=("test", "train"), default="test")
    parser.add_argument("--task", nargs="+")
    parser.add_argument("--live", action="store_true", help="Use SiliconFlow for feedback decisions; costs money.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cap", type=int, choices=(2, 3), default=3)
    args = parser.parse_args()
    data = json.loads((ROOT / "inputs/archive.json").read_text(encoding="utf-8"))
    planned = list(jobs(data, args.partition, args.task))
    if not planned:
        parser.error("No eligible calls in selection")
    if (args.live or args.task or args.partition != "test" or args.cap != 3) and not args.out:
        parser.error("Use a separate --out for a different run")
    target = (args.out or ROOT / "results").resolve()
    if args.out and target == ROOT / "results":
        parser.error("Use another path for a custom run")
    print("Episodes:", len(planned))
    if args.live:
        from research.config import configure_api
        if target.exists() and any(target.iterdir()):
            parser.error("Live runs require a new output directory; do not overwrite a paid run")
        limit = sum((args.cap - 1) for job in planned if job[4] != "retry" and job[3] != "clean")
        print("Maximum model requests:", limit)
        configure_api()
    target.mkdir(parents=True, exist_ok=True)
    natural(data, target)
    database = get_db()
    start = time.perf_counter()
    records = []
    with (target / "replay.jsonl").open("w", encoding="utf-8") as stream:
        for job in planned:
            row = episode(database, *job, live=args.live, cap=args.cap)
            records.append(row)
            print(json.dumps(row, sort_keys=True), file=stream, flush=True)
    elapsed = time.perf_counter() - start
    summarize(records, target)
    details = {"seconds_excluding_load_and_summary": elapsed, "episodes": len(records),
               "mode": "siliconflow" if args.live else "deterministic", "partition": args.partition,
               "input_sha256": hashlib.sha256((ROOT / "inputs/archive.json").read_bytes()).hexdigest(),
               "tool_cap": args.cap, "model_cap": args.cap - 1 if args.live else 0}
    (target / "run.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(details)


if __name__ == "__main__":
    main()
