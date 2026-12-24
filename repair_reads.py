"""Post-hoc offline intervention. Resolve ambiguous verification on read timeouts."""
import argparse
from collections import Counter
import json
from pathlib import Path

import experiment as study
from online_study import TARGET, decode, request_body, read_lines


def decision_for(saved, tracking, provider=None):
    def respond(packet, history):
        if packet["requested"] == study.READ and packet["status"] == "TIMEOUT":
            tracking["routed_reads"] += 1
            return "retry"
        options = ("retry", "normalize", "stop", "verify")
        enforced = {study.choose("bounded", packet, lambda *unused: choice, []) for choice in options}
        if len(enforced) == 1:
            return next(iter(enforced))
        if provider is not None:
            return provider(packet, history)
        entry = saved["generations"][len(history)]
        if request_body(packet) != entry["request"]:
            raise ValueError("No recorded answer for this packet")
        history.append(entry)
        tracking.update(entry["usage"])
        return decode(entry["reply"])
    return respond


def evaluate(folder):
    data = json.loads((study.ROOT / "inputs/archive.json").read_text())
    database = study.get_db()
    originals = {(row["task"], row["operation"], row["fault"]): row
                 for row in read_lines(TARGET / "replay.jsonl") if row["policy"] == "bounded"}
    assert len(originals) == 244
    summary = Counter()
    records = []
    for job in study.jobs(data, "test", None):
        if job[4] != "bounded":
            continue
        reference = originals[job[0], job[1], job[3]]
        revised = study.episode(database, *job, live=decision_for(reference, summary), cap=3)
        revised["policy"] = "bounded_with_read_retry"
        if job[3] == "clean":
            assert revised["success"] == reference["success"] == 1
            summary["clean_pass"] += 1
        else:
            summary["n"] += 1
            for key in ("calls", "model_calls", "success", "verified_once", "duplicates", "unwanted"):
                summary[key] += revised[key]
            summary["gained"] += int(revised["success"] > reference["success"])
            summary["regressed"] += int(revised["success"] < reference["success"])
        assert revised["calls"] <= 3 and revised["model_calls"] <= 2
        if job[1] != study.READ or job[3] != "timeout":
            assert reference["events"] == revised["events"]
        records.append(revised)
    summary["calls_per_success"] = round(summary["calls"] / summary["success"], 5)
    summary["estimated_cny"] = (summary["prompt_tokens"] * 2 + summary["completion_tokens"] * 8) / 1e6
    summary["estimated_cny_per_success"] = round(summary["estimated_cny"] / summary["success"], 8)
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "read_repair.json").write_text(json.dumps(dict(summary), indent=2) + "\n")
        with (folder / "read_repair.jsonl").open("w", encoding="utf-8") as stream:
            for result in records:
                print(json.dumps(result, sort_keys=True), file=stream)
    print("Post-hoc, frozen responses only:", dict(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    evaluate(parser.parse_args().out)
