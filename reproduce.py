"""Offline end-to-end verification. Requires the pinned tau2-bench installation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    if not __debug__:
        raise SystemExit("Please run Python without -O for verification.")
    env = {name: value for name, value in os.environ.items() if name not in ("OPENAI_API_KEY", "SILICONFLOW_API_KEY")}
    env.update(LITELLM_LOCAL_MODEL_COST_MAP="True", LOGURU_LEVEL="ERROR", PYTHONDONTWRITEBYTECODE="1")
    def call(*options):
        subprocess.run([sys.executable, "-B", *options], cwd=ROOT, env=env, check=True)
    def compare(destination, relative):
        for file in destination.iterdir():
            expected = ROOT / relative / file.name
            if file.read_text(encoding="utf-8") != expected.read_text(encoding="utf-8"):
                raise ValueError(f"Mismatch in {expected}")
    call("verify.py")
    call("validate_reads.py")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        call("paired_audit.py", "--out", str(folder / "paired"))
        compare(folder / "paired", "results/replication")
        call("check_evidence.py", "--out", str(folder / "catalog"))
        compare(folder / "catalog", "results/replication")
        call("verify_online.py", "--out", str(folder / "routing"))
        call("repair_reads.py", "--out", str(folder / "routing"))
        compare(folder / "routing", "online")
    progress = json.loads((ROOT / "online/progress.json").read_text())
    assert progress["status"] == "complete" and progress["episodes"] == 732
    print("Verified two 114-task audits, catalog, 1,464 rule replays, 732 main and 540 follow-up episodes, and routing.")
    print("No generation requested. Raw dialogue rewards are taken as recorded.")


if __name__ == "__main__":
    main()
