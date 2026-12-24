"""Verify both frozen comparisons against the real Retail toolkit, without network inference."""
import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

from experiment import ROOT, WRITE, episode, get_db, jobs, natural, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", nargs=2, metavar=("TASK", "FAULT"))
    args = parser.parse_args()
    db = get_db()
    archive = ROOT / "inputs/archive.json"
    data = json.loads(archive.read_text(encoding="utf-8"))
    assert len({row["task"] for row in data}) == len(data) == 114
    assert sum(row["reward"] for row in data) == 100
    assert len([row for row in data if row["partition"] == "test"]) == 40
    assert len([row for row in data if row["partition"] == "test" and row["first"]]) == 39
    plan = list(jobs(data, "test", None))
    assert len(plan) == 732
    shown = 0
    for limit, folder in [(3, ROOT / "results"), (2, ROOT / "results/cap2")]:
        meta = json.loads((folder / "run.json").read_text())
        assert meta["input_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
        assert meta["model_cap"] == 0 and meta["tool_cap"] == limit
        records = [json.loads(line) for line in (folder / "replay.jsonl").read_text().splitlines()]
        for job, cached in zip(plan, records, strict=True):
            result = episode(db, *job, cap=limit)
            assert result == cached, (job[0], job[1], job[3], job[4])
            assert result["calls"] <= limit and result["model_calls"] == 0
            assert result["calls"] == len(result["events"])
            assert result["writes"] == sum(event["committed"] for event in result["events"])
            if result["fault"] == "clean":
                assert result["verified_once"] == 1
            if result["policy"] == "bounded":
                assert result["duplicates"] == 0
            assert not result["unwanted"]
            if limit == 3 and args.show == [result["task"], result["fault"]]:
                shown += 1
                print(result["policy"], result["operation"])
                for event in result["events"]:
                    print(f"  {event['step']}. {event['operation']} : {event['status']} "
                          f"(server committed: {event['committed']}) -> {event['decision']}")
                print("  Confirmed:", result["success"], " duplicate writes:", result["duplicates"])
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)
            natural(data, target)
            summarize(records, target)
            for file in ["comparison.csv", "cluster_bootstrap.csv", "failure_classes.csv", "audit.json"]:
                assert (target / file).read_text() == (folder / file).read_text(), file
        with (folder / "comparison.csv").open() as stream:
            all_rows = [row for row in csv.DictReader(stream) if row["fault"] == "all_faults"]
        assert len(all_rows) == 3 and all(row["n"] == "198" for row in all_rows)
        for strategy in ("retry", "typed", "bounded"):
            examples = [row for row in records if row["policy"] == strategy and row["operation"] == WRITE]
            for row in examples:
                if row["fault"] == "lost_ack":
                    assert row["state_match"] == 1 and row["duplicates"] == int(strategy != "bounded")
                    assert row["events"][0]["status"] == "TIMEOUT"
                if row["fault"] == "timeout":
                    assert row["events"][0]["status"] == "TIMEOUT" and not row["events"][0]["committed"]
        print(f"Verified {len(records)} episodes, cap={limit}.")
    if args.show and not shown:
        parser.error("No such test episode, try --show 17 lost_ack")


if __name__ == "__main__":
    main()
