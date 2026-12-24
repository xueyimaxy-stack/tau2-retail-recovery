"""Analyze failed baseline tasks without rerunning any model."""
import csv
import json
from pathlib import Path

from config import EXPLORATION_DIR as RESULT_DIR, RESULTS_DIR, failed_baseline_tasks

OUTPUT_DIR = RESULTS_DIR / "analysis"


def json_text(value):
    """Convert nested data into readable JSON text."""
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def get_failed_actions(action_checks):
    """Extract action checks that did not match."""
    failed = []

    for item in action_checks or []:
        if not isinstance(item, dict):
            continue

        # Preserve the complete failed check, not just its action name.
        if item.get("action_match") is False:
            failed.append(item)

    return failed


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for task_id in failed_baseline_tasks():
        path = RESULT_DIR / f"retail_{task_id}_baseline.json"

        if not path.exists():
            rows.append({
                "task_id": task_id,
                "status": "FILE_MISSING",
            })
            continue

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            metadata = data.get("metadata") or {}
            result = data.get("result") or {}
            reward_info = result.get("reward_info") or {}

            action_checks = reward_info.get("action_checks") or []
            failed_actions = get_failed_actions(action_checks)

            rows.append({
                "task_id": task_id,
                "status": metadata.get("status", ""),
                "outcome": metadata.get("outcome", ""),
                "reward": reward_info.get("reward", ""),
                "tool_errors": metadata.get("tool_errors", ""),
                "reward_basis": json_text(
                    reward_info.get("reward_basis")
                ),
                "reward_breakdown": json_text(
                    reward_info.get("reward_breakdown")
                ),
                "db_check": json_text(
                    reward_info.get("db_check")
                ),
                "failed_actions": json_text(failed_actions),
                "all_action_checks": json_text(action_checks),
                "env_assertions": json_text(
                    reward_info.get("env_assertions")
                ),
                "nl_assertions": json_text(
                    reward_info.get("nl_assertions")
                ),
                "communicate_checks": json_text(
                    reward_info.get("communicate_checks")
                ),
                "reward_info_details": json_text(
                    reward_info.get("info")
                ),
                "termination_reason": result.get(
                    "termination_reason", ""
                ),
                "messages_count": len(result.get("messages") or []),
            })

        except Exception as error:
            rows.append({
                "task_id": task_id,
                "status": "READ_ERROR",
                "outcome": repr(error),
            })

    # Write a spreadsheet-friendly CSV.
    csv_path = OUTPUT_DIR / "baseline_failure_analysis.csv"

    columns = [
        "task_id", "status", "outcome", "reward", "tool_errors",
        "reward_basis", "reward_breakdown", "db_check",
        "failed_actions", "all_action_checks",
        "env_assertions", "nl_assertions",
        "communicate_checks", "reward_info_details",
        "termination_reason", "messages_count",
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # Also write a readable text report.
    report_path = OUTPUT_DIR / "baseline_failure_analysis.txt"

    with report_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write("=" * 70 + "\n")
            f.write(f"TASK {row['task_id']}\n")
            f.write("=" * 70 + "\n")

            for key in columns:
                if key == "task_id":
                    continue
                value = row.get(key, "")
                if value not in ("", None, [], {}):
                    f.write(f"\n{key}:\n{value}\n")

            f.write("\n")

    print("Analysis finished.")
    print(f"Tasks analyzed: {len(rows)}")
    print(f"CSV: {csv_path}")
    print(f"Text report: {report_path}")
    print("\nReward results:")

    for row in rows:
        print(
            f"Task {row['task_id']}: "
            f"Reward={row.get('reward', 'N/A')}, "
            f"Status={row.get('status', 'N/A')}"
        )


if __name__ == "__main__":
    main()
