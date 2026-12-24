"""Run natural-error exploration with failure classification and resume support."""

import argparse
import json
import traceback
import os

from common import (
    register_agents,
    make_run_config,
    run_single_task,
    select_tasks,
    save_result,
    task_id_of,
    jsonable,
)
from config import DOMAIN, NUM_EXPLORATION_TASKS, SEED, EXPLORATION_DIR


# Pause only after two consecutive infrastructure failures.
MAX_CONSECUTIVE_INFRA_FAILURES = 2


def get_reward(result_data):
    """Read reward from the serialized tau2 result."""
    info = result_data.get("reward_info") or {}
    reward = info.get("reward")

    if reward is None:
        reward = result_data.get("reward")

    try:
        return float(reward) if reward is not None else None
    except (TypeError, ValueError):
        return None


def count_tool_errors(result_data):
    """Count tool execution errors without treating them as infrastructure failures."""
    messages = result_data.get("messages") or []
    errors = 0

    for msg in messages:
        if not isinstance(msg, dict):
            continue

        if str(msg.get("role", "")).lower() != "tool":
            continue

        error = msg.get("error")
        status = msg.get("execution_status")

        if isinstance(status, dict):
            status = status.get("value")

        if (
            error not in (None, False, "", 0)
            or str(status).lower() in {"error", "failed", "failure"}
        ):
            errors += 1

    return errors


def classify_exception(error_text):
    """Classify an exception as evaluation or runtime infrastructure failure."""
    text = error_text.lower()

    evaluation_keywords = (
        "calculate_reward",
        "evaluate_nl_assertions",
        "nl assertions",
        "evaluator",
    )

    if any(keyword in text for keyword in evaluation_keywords):
        return "evaluation_failed"

    return "runtime_failed"


def record_error(error_log, record):
    """Append one error record, preserving earlier failures."""
    with error_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", default=DOMAIN)
    parser.add_argument("--num-tasks", type=int, default=NUM_EXPLORATION_TASKS)
    parser.add_argument(
        "--strategy",
        choices=["baseline", "retry", "recovery", "guarded"],
        default="baseline",
    )
    args = parser.parse_args()

    if args.num_tasks < 1 or args.num_tasks > 114 or args.domain != "retail":
        parser.error("Expected retail, with 1–114 tasks.")
    register_agents()

    tasks = select_tasks(args.domain, args.num_tasks)


    if not tasks:
        raise SystemExit(
            f"No tasks returned for domain {args.domain!r}. "
            "Check NUM_EXPLORATION_TASKS."
        )

    EXPLORATION_DIR.mkdir(parents=True, exist_ok=True)

    error_log = EXPLORATION_DIR / "exploration_errors.jsonl"
    progress_file = EXPLORATION_DIR / f"{args.strategy}_progress.json"

    completed = 0
    agent_failures = 0
    infrastructure_failures = 0
    skipped = 0
    total_tool_errors = 0
    consecutive_infra_failures = 0
    stopped = False

    print(
        f"Exploration: {len(tasks)} task(s), "
        f"domain={args.domain}, strategy={args.strategy}",
        flush=True,
    )
    print(
        f"Pause threshold: {MAX_CONSECUTIVE_INFRA_FAILURES} "
        "consecutive infrastructure failures.",
        flush=True,
    )

    for i, task in enumerate(tasks, 1):
        tid = task_id_of(task)

        output_path = (
            EXPLORATION_DIR / f"{args.domain}_{tid}_{args.strategy}.json"
        )

        print(f"\n[{i}/{len(tasks)}] task={tid}", flush=True)

        # Skip any previously scored result, including Reward=0.
        if output_path.exists():
            try:
                existing = json.loads(
                    output_path.read_text(encoding="utf-8")
                )
                existing_result = existing.get("result", {})
                existing_reward = get_reward(existing_result)

                if existing_reward is not None:
                    print(
                        f"  SKIPPED: existing scored result "
                        f"(Reward={existing_reward})",
                        flush=True,
                    )
                    skipped += 1
                    continue

            except (json.JSONDecodeError, OSError, AttributeError):
                pass

            print(
                "  Existing file has no valid reward; rerunning.",
                flush=True,
            )

        try:
            cfg = make_run_config(args.domain, args.strategy)
            result = run_single_task(cfg, task, seed=SEED)

            result_data = jsonable(result)
            reward = get_reward(result_data)
            tool_errors = count_tool_errors(result_data)

            total_tool_errors += tool_errors

            # A missing reward means evaluation did not finish successfully.
            if reward is None:
                infrastructure_failures += 1
                consecutive_infra_failures += 1

                record_error(
                    error_log,
                    {
                        "task_id": tid,
                        "domain": args.domain,
                        "strategy": args.strategy,
                        "error_type": "evaluation_failed",
                        "message": "run_single_task returned without a valid reward.",
                        "tool_errors": tool_errors,
                        "trajectory": result_data,
                    },
                )

                print(
                    "  EVALUATION FAILED: no valid Reward was returned.",
                    flush=True,
                )
                print(
                    "  Available trajectory preserved in the error log.",
                    flush=True,
                )

            else:
                # Reward=0 is a valid experimental outcome, not a program error.
                outcome = "success" if reward >= 1.0 else "agent_failure"

                save_result(
                    result,
                    output_path,
                    {
                        "phase": "exploration",
                        "domain": args.domain,
                        "task_id": tid,
                        "strategy": args.strategy,
                        "repeat": 1,
                        "seed": SEED,
                        "agent_model": cfg.llm_agent,
                        "user_model": cfg.llm_user,
                        "status": "scored",
                        "outcome": outcome,
                        "tool_errors": tool_errors,
                    },
                )

                completed += 1
                consecutive_infra_failures = 0

                if outcome == "agent_failure":
                    agent_failures += 1

                print(
                    f"  SCORED: Reward={reward}, "
                    f"outcome={outcome}, tool_errors={tool_errors}",
                    flush=True,
                )
                print(f"  Saved: {output_path.name}", flush=True)

        except Exception:
            infrastructure_failures += 1
            consecutive_infra_failures += 1

            error_text = traceback.format_exc().replace(os.environ["OPENAI_API_KEY"], "[redacted]")
            error_type = classify_exception(error_text)
            error_signature = error_text.strip().splitlines()[-1]

            record_error(
                error_log,
                {
                    "task_id": tid,
                    "domain": args.domain,
                    "strategy": args.strategy,
                    "error_type": error_type,
                    "error_signature": error_signature,
                    "traceback": error_text,
                },
            )

            print(f"  INFRASTRUCTURE ERROR: {error_type}", flush=True)
            print(error_signature, flush=True)

        # Persist progress after every task.
        progress = {
            "status": "running",
            "completed": completed,
            "agent_failures": agent_failures,
            "infrastructure_failures": infrastructure_failures,
            "skipped": skipped,
            "tool_errors": total_tool_errors,
            "last_task_id": tid,
            "total_selected": len(tasks),
        }

        progress_file.write_text(
            json.dumps(progress, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Only infrastructure failures trigger automatic pausing.
        if consecutive_infra_failures >= MAX_CONSECUTIVE_INFRA_FAILURES:
            print(
                "\nPAUSED: two consecutive infrastructure failures. "
                "Inspect the error log before continuing.",
                flush=True,
            )
            stopped = True
            break

    final_status = "paused" if stopped else "finished"

    final_progress = {
        "status": final_status,
        "completed": completed,
        "agent_failures": agent_failures,
        "infrastructure_failures": infrastructure_failures,
        "skipped": skipped,
        "tool_errors": total_tool_errors,
        "total_selected": len(tasks),
        "next_action": (
            "Inspect infrastructure errors, fix the cause, "
            "then rerun. Previously scored results will be skipped."
            if stopped
            else "Review all results and error records before final analysis."
        ),
    }

    progress_file.write_text(
        json.dumps(final_progress, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== Exploration Summary ==========")
    print(f"Status:                   {final_status}")
    print(f"Scored tasks:             {completed}")
    print(f"Agent failures (Reward 0): {agent_failures}")
    print(f"Infrastructure failures:  {infrastructure_failures}")
    print(f"Skipped existing results: {skipped}")
    print(f"Tool errors:              {total_tool_errors}")
    print(f"Selected tasks:           {len(tasks)}")
    print(f"Results:                  {EXPLORATION_DIR}")
    print(f"Error log:                {error_log}")
    if infrastructure_failures:
        raise SystemExit(1)
    print(f"Progress:                 {progress_file}")


if __name__ == "__main__":
    main()
