"""Reproduce the saved online sweep and evaluate a call-saving implementation offline."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import experiment as study
import online_study as online


def gated_decision(original, tracking):
    responses = iter(original)
    def step(observation, generations):
        entry = next(responses)
        assert online.request_body(observation) == entry["request"]
        actions = ("retry", "stop", "normalize", "verify")
        outcomes = {study.choose("bounded", observation, lambda *unused: action, []) for action in actions}
        if len(outcomes) == 1:
            tracking["forced"] += 1
            tracking["skipped_" + observation["status"]] += 1
            return next(iter(outcomes))
        generations.append(entry)
        tracking["kept"] += 1
        tracking.update(entry["usage"])
        return online.decode(entry["reply"])
    return step


def verify(target):
    online.run(False)
    records = online.read_lines(online.TARGET / "replay.jsonl")
    ledger = online.Ledger(online.TARGET / "requests.jsonl")
    assert ledger.attempts <= online.ATTEMPT_LIMIT and ledger.attempts * online.RESERVE <= online.BUDGET
    assert len(ledger.answers) == sum(record["model_calls"] for record in records)
    assert all(reply["model"] == online.MODEL_ID for reply in ledger.answers.values())
    assert all(row["verified_once"] for row in records if row["fault"] == "clean")
    assert all(row["calls"] <= 3 and row["model_calls"] <= 2 for row in records)
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        online.aggregate(records, folder)
        for name in ("model_cost.csv", "comparison.csv", "cluster_bootstrap.csv"):
            assert (folder / name).read_text() == (online.TARGET / name).read_text(), name
    tracking = Counter()
    database = study.get_db()
    outputs, proposals, fault_changes = [], [], []
    by_key = {}
    for row in records:
        keys = (row["task"], row["operation"], row["fault"])
        by_key.setdefault(keys, {})[row["policy"]] = row
        generations = iter(row["generations"])
        for event in row["events"]:
            if row["policy"] == "retry" or "feedback" not in event:
                continue
            generation = next(generations)
            inferred = online.decode(generation["reply"])
            proposals.append({"task": row["task"], "operation": row["operation"], "fault": row["fault"],
                              "policy": row["policy"], "step": event["step"], "observed": event["feedback"]["status"],
                              "proposed": inferred, "executed": event["decision"], "overridden": int(inferred != event["decision"])})
    assert len(proposals) == len(ledger.answers)
    for key, arms in by_key.items():
        assert set(arms) == set(study.POLICIES)
        assert len({row["before_sha256"] for row in arms.values()}) == 1
        if key[2] == "clean":
            continue
        for first, second in (("retry","typed"), ("retry","bounded"), ("typed","bounded")):
            fault_changes.append({"task": key[0], "operation": key[1], "fault": key[2], "from": first, "to": second,
                                  "recovery_delta": arms[second]["success"] - arms[first]["success"],
                                  "safe_delta": arms[second]["verified_once"] - arms[first]["verified_once"],
                                  "calls_delta": arms[second]["calls"] - arms[first]["calls"]})
    data = json.loads((study.ROOT / "inputs/archive.json").read_text())
    for job in study.jobs(data, "test", None):
        if job[4] != "bounded":
            continue
        row = by_key[job[0], job[1], job[3]]["bounded"]
        decision = gated_decision(row["generations"], tracking)
        result = study.episode(database, *job, live=decision, cap=3)
        for field in row:
            if field not in ("generations", "model_calls"):
                assert row[field] == result[field], (job, field)
        outputs.append({"task": row["task"], "operation": row["operation"], "fault": row["fault"],
                        "original_model_calls": row["model_calls"], "retained_calls": result["model_calls"],
                        "success": result["success"], "duplicates": result["duplicates"], "tool_calls": result["calls"]})
    assert tracking["forced"] + tracking["kept"] == sum(item["original_model_calls"] for item in outputs)
    assert len(outputs) == 244
    tracking["estimated_retained_cny"] = (tracking["prompt_tokens"] * 2 + tracking["completion_tokens"] * 8) / 1e6
    print("Offline call routing. All event traces identical.", dict(tracking))
    print("Overrides:", Counter(row["observed"] for row in proposals if row["overridden"]))
    if target:
        target.mkdir(parents=True, exist_ok=True)
        study.write_table(target / "gating.csv", outputs)
        study.write_table(target / "decisions.csv", proposals)
        study.write_table(target / "paired_changes.csv", fault_changes)
        (target / "gating.json").write_text(json.dumps(dict(tracking), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write derived tables only. Never sends a model request.")
    verify(parser.parse_args().out)
