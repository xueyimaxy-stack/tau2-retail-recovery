"""Compare baseline, retry, and recovery on the same benchmark task IDs."""
import argparse
import json
from common import register_agents, make_run_config, run_single_task, select_tasks, save_result, task_id_of
from config import DOMAIN, NUM_COMPARISON_TASKS, REPEATS, SEED, COMPARISON_DIR, STRATEGIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", default=DOMAIN)
    parser.add_argument("--num-tasks", type=int, default=NUM_COMPARISON_TASKS)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=STRATEGIES)
    args = parser.parse_args()
    if args.domain != "retail" or args.num_tasks > 114 or len(set(args.strategies)) != len(args.strategies):
        parser.error("Expected retail, up to 114 tasks and distinct strategies.")
    if args.num_tasks < 1 or args.repeats < 1:
        raise SystemExit("--num-tasks and --repeats must be at least 1")
    register_agents()
    tasks = select_tasks(args.domain, args.num_tasks)
    if not tasks:
        raise SystemExit(f"No tasks returned for domain {args.domain!r}")
    total = len(tasks) * len(args.strategies) * args.repeats
    print(f"Planned live runs: {total} ({len(tasks)} tasks × {len(args.strategies)} strategies × {args.repeats} repeat(s))")
    print("Each run starts from the benchmark task's initial state. Same task IDs and seed schedule across strategies.")
    print("This is a natural-error comparison, not an identical injected-fault replay.")
    n = 0
    for task in tasks:
        tid = task_id_of(task)
        for rep in range(args.repeats):
            seed = SEED + rep
            for strategy in args.strategies:
                n += 1
                print(f"[{n}/{total}] task={tid} repeat={rep+1} strategy={strategy}", flush=True)
                path = COMPARISON_DIR / f"{args.domain}_{tid}_{strategy}_r{rep+1}.json"
                if path.exists():
                    previous = json.loads(path.read_text(encoding="utf-8"))
                    reward = (previous["result"].get("reward_info") or {}).get("reward")
                    if reward is not None and previous["metadata"]["seed"] == seed:
                        print("Already scored; skipping.")
                        continue
                cfg = make_run_config(args.domain, strategy)
                result = run_single_task(cfg, task, seed=seed)
                save_result(result, path, {
                    "phase": "comparison", "domain": args.domain, "task_id": tid,
                    "strategy": strategy, "repeat": rep+1, "seed": seed,
                    "agent_model": cfg.llm_agent, "user_model": cfg.llm_user,
                })
    print(f"Saved trajectories to {COMPARISON_DIR}")

if __name__ == "__main__":
    main()
