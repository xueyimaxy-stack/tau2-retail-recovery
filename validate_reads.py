"""Follow-up on other order IDs. Enforce one cumulative request cap across both studies."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time

import experiment as study
import online_study as online
from repair_reads import decision_for

FOLDER = study.ROOT / "validation"
REVISED = "bounded_with_read_retry"
LIMIT = 880


def sample():
    data = json.loads((study.ROOT / "inputs/archive.json").read_text())
    excluded = {args["order_id"] for row in data if row["partition"] == "test" for args in row["first"].values()}
    records = {}
    for item in sorted(data, key=lambda row: int(row["task"])):
        args = item["first"].get(study.READ)
        if item["partition"] == "train" and args and args["order_id"] not in excluded:
            records.setdefault(args["order_id"], (item["task"], args))
    assert len(records) == 27 and not excluded.intersection(records)
    jobs = [(task, study.READ, args, fault, arm) for task, args in records.values()
            for fault in study.STANDARD for arm in (*study.POLICIES, REVISED)]
    random.Random(43).shuffle(jobs)
    return jobs


def tables(rows, folder):
    values = []
    for fault in ("all_faults", *study.STANDARD):
        for arm in (*study.POLICIES, REVISED):
            group = [row for row in rows if row["policy"] == arm and
                     (row["fault"] != "clean" if fault == "all_faults" else row["fault"] == fault)]
            assert len(group) == (108 if fault == "all_faults" else 27)
            totals = {field: sum(row[field] for row in group) for field in ("success","calls","model_calls","writes")}
            assert totals["writes"] == 0
            usage = Counter()
            for row in group:
                for entry in row["generations"]:
                    usage.update(entry["usage"])
            cost = (2 * usage["prompt_tokens"] + 8 * usage["completion_tokens"]) / 1e6
            values.append({"fault": fault, "policy": arm, "n":len(group), **totals,
                           "estimated_cny": cost, "calls_per_success": round(totals["calls"] / totals["success"],5)
                           if totals["success"] else None})
    study.write_table(folder / "comparison.csv", values)
    for row in values[:4]:
        print(row)


def execute(live):
    ledger_path = online.TARGET / "requests.jsonl"
    previous = online.Ledger(ledger_path)
    progress = json.loads((online.TARGET / "progress.json").read_text())
    assert progress["status"] == "complete" and previous.attempts == progress["requests_reserved"] == 424
    online.ATTEMPT_LIMIT = LIMIT - previous.attempts
    assert online.ATTEMPT_LIMIT * online.RESERVE + previous.attempts * online.RESERVE <= online.BUDGET
    plan = sample()
    metadata = {"main_ledger_hash": hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
                "shuffle_seed": 43, "main_attempts": previous.attempts,
                "remaining_attempts": online.ATTEMPT_LIMIT, "model": online.MODEL_ID,
                "jobs": [online.job_id(job) for job in plan]}
    assert len(set(metadata["jobs"])) == len(plan) == 540
    if live:
        FOLDER.mkdir(exist_ok=True)
        if not (FOLDER / "plan.json").exists():
            if any(FOLDER.iterdir()):
                raise ValueError("Existing output lacks protocol")
            online.atomic(FOLDER / "plan.json", metadata)
    assert metadata == json.loads((FOLDER / "plan.json").read_text())
    ledger = online.Ledger(FOLDER / "requests.jsonl")
    assert previous.attempts + ledger.attempts <= LIMIT
    prior = online.read_lines(FOLDER / "replay.jsonl")
    database = study.get_db()

    def run_job(job, replay=False):
        def propose(packet, history):
            body = online.request_body(packet)
            key = f"{online.job_id(job)}/{len(history) + 1}"
            observed = ledger.answers[key] if replay else ledger.generate(key, body)
            assert body == observed["request"] and observed["model"] == online.MODEL_ID
            history.append(observed)
            return online.decode(observed["reply"])
        task, tool, args, fault, arm = job
        handler = decision_for(None, Counter(), propose) if arm == REVISED else propose
        result = study.episode(database, task, tool, args, fault, "bounded" if arm == REVISED else arm, live=handler)
        result["policy"] = arm
        assert result["calls"] <= 3 and result["model_calls"] <= 2 and not result["writes"]
        return result

    assert len(prior) <= len(plan)
    for job, row in zip(plan, prior):
        assert row == run_job(job, True)
    status = FOLDER / "progress.json"
    if not live:
        import tempfile
        assert len(prior) == len(plan) and sum(row["model_calls"] for row in prior) == len(ledger.answers)
        assert json.loads(status.read_text())["status"] == "complete"
        with tempfile.TemporaryDirectory() as temp:
            tables(prior, Path(temp))
            assert (Path(temp) / "comparison.csv").read_text() == (FOLDER / "comparison.csv").read_text()
        print("Verified 540 additional read episodes offline.", ledger.stats())
        return
    if len(prior) == len(plan) and status.exists() and json.loads(status.read_text())["status"] == "complete":
        return
    online.configure_api()
    earlier = json.loads(status.read_text())["seconds"] if status.exists() else 0
    start = time.perf_counter()
    def log(label):
        stats = ledger.stats()
        combined = previous.attempts + stats["requests_reserved"]
        assert combined <= LIMIT
        online.atomic(status, {"status":label, "episodes":len(prior), "seconds": earlier + round(time.perf_counter()-start,3),
                              "combined_attempts":combined, "combined_reserved_cny":combined * online.RESERVE / 1e6,
                              "combined_estimated_uncached_cny":round(previous.stats()["estimated_uncached_cny"]
                                   + stats["estimated_uncached_cny"], 6), **stats})
    log("running")
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(run_job, plan[len(prior):]):
                online.append(FOLDER / "replay.jsonl", result)
                prior.append(result)
                if len(prior) % 20 == 0:
                    log("running")
        tables(prior, FOLDER)
        log("complete")
    except BaseException:
        online.HALT.set()
        log("paused")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Billable follow-up, shares the main study's cap")
    if parser.parse_args().run:
        import fcntl
        with (study.ROOT / ".online.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(True)
    else:
        execute(False)
