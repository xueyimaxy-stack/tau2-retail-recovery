"""Bounded, resumable online decisions for the paired A4 replay. Default: verify only."""
import argparse
import hashlib
import json
import os
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

import experiment as study
from research.config import API_BASE, MODEL, configure_api

TARGET = study.ROOT / "online"
MODEL_ID = MODEL.removeprefix("openai/")
ATTEMPT_LIMIT = 880
RESERVE = 2048 * 2 + 128 * 8
BUDGET = 5_000_000
LOCK = threading.Lock()
HALT = threading.Event()


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    scratch.replace(path)


def read_lines(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append(path, obj):
    with path.open("a", encoding="utf-8") as stream:
        print(json.dumps(obj, ensure_ascii=False, sort_keys=True), file=stream, flush=True)
        os.fsync(stream.fileno())


def request_body(packet):
    body = {
        "model": MODEL_ID, "temperature": 0, "max_tokens": 128, "enable_thinking": False,
        "messages": [{"role": "system", "content": study.PROMPT},
                     {"role": "user", "content": json.dumps(packet, sort_keys=True)}],
        "response_format": {"type": "json_object"},
    }
    if len(json.dumps(body, ensure_ascii=True).encode()) > 1400:
        raise ValueError("Input would exceed the short-packet guard")
    return body


def decode(content):
    try:
        action = json.loads(content)["action"]
    except (KeyError, ValueError, TypeError):
        return "stop"
    return action if action in ("retry", "verify", "normalize", "stop") else "stop"


def job_id(job):
    return "/".join([job[0], job[1], job[3], job[4]])


class Ledger:
    def __init__(self, path):
        self.path = path
        self.attempts = 0
        self.answers = {}
        self.totals = Counter()
        for record in read_lines(path):
            self.apply(record)

    def apply(self, record):
        if record["type"] == "reserve":
            self.attempts += 1
            if record["serial"] != self.attempts:
                raise ValueError("Unexpected request ledger sequence")
        elif record["type"] == "result":
            key = record["decision"]
            if key in self.answers:
                raise ValueError("A decision has multiple replies")
            self.answers[key] = record["generation"]
            usage = record["generation"]["usage"]
            self.totals.update({field: usage[field] for field in ("prompt_tokens", "completion_tokens")})
            if usage["prompt_tokens"] > 2048 or usage["completion_tokens"] > 128:
                HALT.set()
                raise RuntimeError("Measured tokens exceeded the reserved request envelope; stopping")

    def record(self, entry):
        entry["utc"] = now()
        append(self.path, entry)
        self.apply(entry)

    def reserve(self, decision):
        with LOCK:
            if HALT.is_set() or self.attempts >= ATTEMPT_LIMIT or (self.attempts + 1) * RESERVE > BUDGET:
                raise RuntimeError("Stopped at the request or monetary limit")
            serial = self.attempts + 1
            self.record({"type": "reserve", "decision": decision, "serial": serial})
            return serial

    def generate(self, key, body):
        with LOCK:
            if key in self.answers:
                cached = self.answers[key]
                if cached["request"] != body:
                    raise ValueError("The saved request changed; refusing to mix protocols")
                return cached
        for delay in (0, 4, 12):
            if delay and HALT.wait(delay):
                break
            serial = self.reserve(key)
            status = None
            try:
                response = requests.post(
                    API_BASE + "/chat/completions", json=body, allow_redirects=False,
                    headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
                    timeout=(8, 45),
                )
                status = response.status_code
                if status == 200:
                    payload = response.json()
                    usage = payload["usage"]
                    generation = {
                        "request": body, "reply": payload["choices"][0]["message"]["content"],
                        "model": payload.get("model"),
                        "usage": {field: int(usage[field]) for field in ("prompt_tokens", "completion_tokens")},
                    }
                    with LOCK:
                        self.record({"type": "result", "serial": serial, "decision": key, "generation": generation})
                    return generation
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
                pass
            with LOCK:
                self.record({"type": "transport", "serial": serial, "decision": key, "status": status})
            if status is not None and status not in (408, 429, 500, 502, 503, 504):
                break
        HALT.set()
        raise RuntimeError(f"Provider did not return a usable completion (HTTP {status}); no task reward assigned")

    def stats(self):
        with LOCK:
            return {
                "requests_reserved": self.attempts,
                "answers": len(self.answers),
                "reserved_ceiling_cny": self.attempts * RESERVE / 1e6,
                "unconfirmed_requests": self.attempts - len(self.answers),
                "estimated_uncached_cny": (2 * self.totals["prompt_tokens"] + 8 * self.totals["completion_tokens"]) / 1e6,
                **self.totals,
            }


def run_episode(database, job, ledger, saved=None):
    def respond(packet, history):
        body = request_body(packet)
        decision = f"{job_id(job)}/{len(history) + 1}"
        if saved is None:
            entry = ledger.generate(decision, body)
        else:
            entry = ledger.answers[decision]
            if entry["request"] != body:
                raise ValueError(f"Request differs in {decision}")
        history.append(entry)
        return decode(entry["reply"])

    result = study.episode(database, *job, live=respond, cap=3)
    if result["calls"] > 3 or result["model_calls"] > 2:
        raise ValueError("Policy exceeded its budget")
    if saved is not None and result != saved:
        raise ValueError("Replay differs: " + job_id(job))
    return result


def aggregate(rows, target):
    study.summarize(rows, target)
    costs = []
    for policy in study.POLICIES:
        selected = [row for row in rows if row["policy"] == policy and row["fault"] != "clean"]
        usage = Counter()
        for row in selected:
            for response in row["generations"]:
                usage.update(response["usage"])
        success = sum(row["success"] for row in selected)
        amount = (usage["prompt_tokens"] * 2 + usage["completion_tokens"] * 8) / 1e6
        costs.append({"policy": policy, "cases": len(selected), "successes": success,
                      "model_calls": sum(row["model_calls"] for row in selected),
                      "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
                      "estimated_uncached_cny": amount,
                      "estimated_cny_per_success": round(amount / success, 8) if success else None})
    study.write_table(target / "model_cost.csv", costs)


def run(live):
    source = study.ROOT / "inputs/archive.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    plan = list(study.jobs(data, "test", None))
    if len(plan) != 732 or len(set(map(job_id, plan))) != 732:
        raise ValueError("Unexpected selection")
    random.Random(42).shuffle(plan)
    database = study.get_db()
    meta = {
        "model": MODEL_ID, "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "prompt_sha256": study.digest(study.PROMPT), "max_requests": ATTEMPT_LIMIT,
        "reserved_micro_cny_per_attempt": RESERVE, "max_tool_attempts": 3,
        "max_model_decisions": 2, "shuffle_seed": 42, "plan": list(map(job_id, plan)),
    }
    if not live and not (TARGET / "plan.json").exists():
        raise SystemExit("No completed study to verify. --run requires authorization and incurs fees.")
    TARGET.mkdir(exist_ok=True)
    if (TARGET / "plan.json").exists():
        if meta != json.loads((TARGET / "plan.json").read_text()):
            raise ValueError("The frozen protocol changed")
    else:
        if any(TARGET.iterdir()):
            raise ValueError("Directory is not a fresh run")
        atomic(TARGET / "plan.json", meta)
    ledger = Ledger(TARGET / "requests.jsonl")
    completed = read_lines(TARGET / "replay.jsonl")
    if len(completed) > len(plan):
        raise ValueError("Too many saved episodes")
    for job, row in zip(plan, completed):
        run_episode(database, job, ledger, row)
    if not live:
        if len(completed) != len(plan):
            raise SystemExit(f"Partial run verified: {len(completed)}/{len(plan)}")
        print(f"Reproduced {len(completed)} episodes from saved replies; no network request.", ledger.stats())
        return
    if len(completed) == len(plan):
        aggregate(completed, TARGET)
        print("Already complete; no new requests.")
        return
    configure_api()
    start = time.perf_counter()
    progress_path = TARGET / "progress.json"
    previous = json.loads(progress_path.read_text()).get("active_seconds", 0) if progress_path.exists() else 0
    def progress(status):
        atomic(progress_path, {"status": status, "episodes": len(completed), "planned": len(plan),
                               "active_seconds": previous + round(time.perf_counter() - start, 3),
                               "utc": now(), **ledger.stats()})
    def execute(job):
        if HALT.is_set():
            raise RuntimeError("Paused after an upstream failure")
        return run_episode(database, job, ledger)
    progress("running")
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for row in pool.map(execute, plan[len(completed):]):
                append(TARGET / "replay.jsonl", row)
                completed.append(row)
                if len(completed) % 12 == 0:
                    progress("running")
                if len(completed) % 60 == 0:
                    print("Saved", len(completed), "of", len(plan), ledger.stats())
        aggregate(completed, TARGET)
    except BaseException:
        HALT.set()
        progress("paused")
        raise
    progress("complete")
    print("Verified budget:", ledger.stats())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Start or resume paid requests within this single ledger")
    args = parser.parse_args()
    if args.run:
        import fcntl
        with (study.ROOT / ".online.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(True)
    else:
        run(False)
