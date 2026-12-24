"""Re-execute actual and expected mutations for every failed retail dialogue, offline."""
import argparse
import json
from pathlib import Path

from experiment import RetailTools, get_db, write_table

MUTATIONS = ("cancel_", "modify_", "return_", "exchange_")


def execute(db, calls):
    state = db.model_copy(deep=True)
    toolkit = RetailTools(state)
    rejected = []
    for call in calls:
        if call["name"].startswith(MUTATIONS):
            try:
                toolkit.use_tool(call["name"], **call["arguments"])
            except ValueError:
                rejected.append(call["name"])
    return state, rejected


def differences(reference, actual):
    fields = []
    for kind in ("orders", "users", "products"):
        left, right = getattr(reference, kind), getattr(actual, kind)
        assert left.keys() == right.keys()
        for key in left:
            if left[key] != right[key]:
                first = left[key].model_dump(mode="json")
                second = right[key].model_dump(mode="json")
                fields.extend(kind + "." + field for field in sorted(first) if first[field] != second[field])
    return fields


def audit(source, out):
    database = get_db()
    rows = []
    for path in source.glob("retail_*_baseline.json"):
        result = json.loads(path.read_text())["result"]
        reward = result["reward_info"]
        if reward["reward"] != 0:
            continue
        proposed = [call for message in result["messages"] if message["role"] == "assistant"
                    for call in message.get("tool_calls") or [] if call["name"].startswith(MUTATIONS)]
        expected = [entry["action"] for entry in reward["action_checks"] or [] if entry["tool_type"] == "write"]
        actual_db, actual_rejected = execute(database, proposed)
        ref_db, ref_rejected = execute(database, expected)
        diffs = differences(ref_db, actual_db)
        matched = not diffs
        assert matched == reward["db_check"]["db_match"], (path.name, diffs)
        rows.append({"task": int(result["task_id"]), "recorded_db_match": int(matched),
                     "proposed_writes": len(proposed), "reference_writes": len(expected),
                     "proposed_rejected": "|".join(actual_rejected), "reference_rejected": "|".join(ref_rejected),
                     "differing_fields": "|".join(diffs)})
    rows.sort(key=lambda entry: entry["task"])
    write_table(out, rows)
    print("Reproduced final DB checks for", len(rows), "failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    audit(options.source, options.out)
