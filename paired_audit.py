"""Pair all valid conversations and export the failure audit without API access."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from experiment import ROOT, natural, write_table


def load(name):
    items = json.loads((ROOT / "inputs" / f"{name}.json").read_text(encoding="utf-8"))
    grouped = {item["task"]: item for item in items}
    if len(grouped) != 114 or len(items) != len(grouped):
        raise ValueError("Need exactly 114 distinct retail task IDs")
    for item in items:
        assert item["reward"] in (0, 1)
        assert item["reward"] == math.prod(item["breakdown"].values())
        assert item["seed"] == 42
    return grouped


def checks(item):
    return "+".join(key for key, value in item["breakdown"].items() if not value) or "pass"


def compare(target):
    before, after = load("archive"), load("replication")
    assert before.keys() == after.keys()
    comparisons = {(1, 1): "both_pass", (1, 0): "new_failure", (0, 1): "now_pass", (0, 0): "both_fail"}
    groups = {name: [] for name in comparisons.values()}
    rows = []
    for task in sorted(before, key=int):
        first, second = before[task], after[task]
        assert first["model"] == second["model"] and first["partition"] == second["partition"]
        label = comparisons[first["reward"], second["reward"]]
        groups[label].append(task)
        rows.append({"task": task, "split": first["partition"], "status": label,
                     "archive_reward": int(first["reward"]), "replication_reward": int(second["reward"]),
                     "archive_checks": checks(first), "replication_checks": checks(second),
                     "archive_tool_errors": len(first["errors"]), "replication_tool_errors": len(second["errors"]),
                     "replication_unmet": " | ".join(second["unmet"]),
                     "replication_operations_with_errors": " | ".join(item["operation"] for item in second["errors"])})
    new = len(groups["new_failure"])
    improved = len(groups["now_pass"])
    flipped = new + improved
    exact = min(1, 2 * sum(math.comb(flipped, count) for count in range(min(new, improved) + 1)) / 2**flipped)
    details = {"counts": {name: len(tasks) for name, tasks in groups.items()},
               "ids": {name: tasks for name, tasks in groups.items() if name != "both_pass"},
               "difference_pp": round((improved - new) * 100 / len(rows), 4), "exact_mcnemar_two_sided": exact}
    target.mkdir(exist_ok=True, parents=True)
    write_table(target / "paired_baselines.csv", rows)
    (target / "paired_summary.json").write_text(json.dumps(details, indent=2) + "\n")
    natural(list(after.values()), target)
    print(details)
    print((target / "audit.json").read_text())
    print("Replicated success:", sum(row["replication_reward"] for row in rows))
    print("Replicated success by partition:", dict(Counter(row["split"] for row in rows if row["replication_reward"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/replication")
    compare(parser.parse_args().out)
