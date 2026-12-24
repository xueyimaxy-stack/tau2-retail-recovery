# When should a retail agent retry a write?

**Track A4 · CUHK-Shenzhen NLP, Fall 2026.**

We test how a retail agent should respond when a tool fails. A timed-out lookup can be retried safely. A timed-out address update may already have changed the order. Compare these cases in [Replay.html](Replay.html) by downloading the file and opening it locally, or [reproduce the results](#reproduce-without-api-access) using saved model replies.

## Main results

Both 114-task retail baselines passed 100/114, with only six failures in common. A tool error occurred in three of the replication's 14 failures. The controlled study therefore uses all eligible test operations regardless of their conversation reward.

| Online policy | Recovered / 198 | Rate | Duplicate-free wins | Extra writes | Tool attempts / win | Extra model calls | Est. CNY / win |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain retry | 106 | 53.54% | 99 | 7 | 4.67 | 0 | 0 |
| Typed feedback | 108 | 54.55% | 108 | 0 | 3.06 | 212 | 0.000724 |
| Bounded repair | 109 | 55.05% | 109 | 0 | 2.94 | 212 | 0.000717 |

All policies passed all 46 clean controls. Bounded repair gained six cases over typed feedback and lost five. Its paired 95% task-bootstrap interval for the difference in duplicate-free recovery spans −3.03 to +3.54 percentage points. One additional success is weak evidence for a policy advantage. The experiment measures operation recovery, with 39 source tasks and seven address updates.

**Why the improvement was small.** In 36/39 read timeouts, the bounded agent proposed `verify`. The executor only allowed verification of a write. The trace therefore ends at an inapplicable proposal. Routing a read timeout directly to retry yielded 145/198 in a post-hoc replay, with zero regressions or duplicates. We also bypassed the model for forced decisions. The revised replay used 46 saved answers. See `online/read_repair.json` and `repair_reads.py`. The corresponding estimates describe a hypothetical replay. They are separate from the three measured arms.

**Online follow-up.** We sorted the archived training partition by numeric task ID and took the first lookup for every distinct order absent from the main study. We froze these 27 targets before calling the model again. We used the same read faults, limits and prompt, shuffling by seed 43. Each arm faced 108 faults and 27 clean checks. Plain retry recovered 54, typed feedback 57, bounded repair 57 and revised repair 81. The revised arm recovered every timeout versus 3/27 for bounded repair. No other fault-class total changed. All clean controls passed. The revised policy used 189 tool calls versus 165, but required 2.33 calls per success versus 2.89 and 27 model decisions versus 108. The read-only follow-up tests new order IDs under the same templates. It cannot establish the effect on write safety or complete dialogue accuracy.

**Usage.** The main sweep used 424 new completions in 83.071 seconds. The follow-up used 243 in 46.707 seconds. Both used four workers. Estimated additional cost was 0.156408 + 0.089256 = **0.245664 CNY** at the stated uncached rates. `validation/progress.json` records the combined attempt count and the conservative reservation for both sweeps. No provider invoice was consulted.

## Deterministic reference

Under a three-tool-attempt cap, plain retry, typed feedback and bounded repair confirmed **106, 152 and 145 of 198** faulty operations. The last two both recovered **145 without duplicate writes**. Read-back avoided seven repeated updates and sacrificed seven completions when a subsequent rate limit blocked verification.

## What these numbers are

1. The **archived baseline** is the team's existing run of 114 English retail dialogues (2026-12-14). It scored 100/114. Nine dialogues had explicit tool errors, only two of which failed. The 14 failures are not a tool-error test set. The original agent and user IDs were both `openai/deepseek-ai/DeepSeek-V4.1-Flash` (LiteLLM routing prefix, SiliconFlow China). The supplied code sets temperature 0.0 and trial seed 42. Role assignment uses TextRunConfig seed 300. The original judge model is not recorded. No historical reward was changed.
2. The **controlled study** consumes the first archived order lookup and first pending-address update per official test task when present. Task 5 has neither. These are proposed actions, not ground-truth labels. The simulation checks recovery of the specified operation, not whether choosing it was correct in the dialogue. The 39 read and 7 write requests come from 39 source tasks. They are neither the same operation classes as the natural errors nor an unseen user study. We inspected the baseline before constructing this retrospective evaluation.
3. The **full replication** reuses the dialogue settings, with an explicit DeepSeek language judge. `paired_audit.py` joins both complete baselines by task ID. See `results/replication/paired_baselines.csv` and `失败复盘.md`. The full baseline was run again under the same policy. A change in outcomes cannot be attributed to a new intervention.
4. The **online recovery experiment** substitutes fresh decisions for the typed and bounded handlers. Plain retry is the same fixed reference, so it makes no new model calls. All policies have the same ceiling. This is a conditional experiment on tool operations, independent of the baseline reward. The historical prompt variants in `research/` serve a different purpose.

## Reproduce without API access

Use Python 3.12, Git and uv. Start in an empty directory. The commands below place this project in `A4` alongside the pinned benchmark.

```sh
git clone https://github.com/xueyimaxy-stack/tau2-retail-recovery.git A4
git clone https://github.com/sierra-research/tau2-bench.git
git -C tau2-bench checkout --detach d92229001ad574251e4696545abcae1e74c3edaf
cd tau2-bench
uv sync --frozen --no-dev
cd ../A4
export TAU2_DATA_DIR="$(cd ../tau2-bench/data && pwd)"
export LITELLM_LOCAL_MODEL_COST_MAP=True
PY=../tau2-bench/.venv/bin/python
"$PY" reproduce.py
"$PY" verify.py --show 17 lost_ack
"$PY" experiment.py --out reproduced
"$PY" experiment.py --cap 2 --out reproduced-cap2
"$PY" demo.py
```

Windows PowerShell after cloning, checking out the same commit and running uv sync in the repo:

```powershell
cd ..\A4
$env:TAU2_DATA_DIR = (Resolve-Path ..\tau2-bench\data).Path
$env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'
$py = '..\tau2-bench\.venv\Scripts\python.exe'
& $py reproduce.py
& $py verify.py --show 17 lost_ack
& $py experiment.py --out reproduced
& $py experiment.py --cap 2 --out reproduced-cap2
& $py demo.py
```

The pinned repository's pyproject.toml and uv.lock are the environment specification. Primary run: macOS arm64, Apple M4, CPython 3.12.16, tau2 2.0.0. No extra GPU or online model required. The first command for verification does not overwrite the stored data. It re-executes 1,464 rule episodes and 732 model-assisted comparison episodes, using recorded responses. It checks events, writes, before/after hashes, calls, catalog evidence and regenerated tables. It also verifies a call-saving variant on all 244 bounded episodes. It uses recorded dialogue rewards and does not rerun the judge. Pass `--show 17 timeout_then_429` to inspect the failure case. Never use Python's -O flag when verifying; it disables assertions.

## Study contract

- `inputs/archive.json` contains a minimal derived record per task: model, seed, partition, original-file SHA-256, reward components, unmet assertions, tool error types and first eligible tool arguments. The addresses refer to fictional benchmark entities. Private exports, credentials, error logs and raw dialogue text are not included. If you have the original team archive, regenerate the file with `"$PY" extract.py /path/to/research/results/exploration --out regenerated.json`. The script excludes progress files, the old task-0 variant, and non-baseline trajectories. File hashes refer to the original bytes.
- `experiment.py` is a hand-written decision loop, not an agent framework. It creates a fresh isolated order copy per episode and invokes only get_order_details and modify_pending_order_address from the original RetailTools. It assumes authorization. These functions consult only the selected order. No other write target is available. The reference state is constructed from the initial order and desired fields; no private commit bit or uncorrupted ID is in the policy packet.
- Inject the same schedule at the same attempt numbers for each policy. Each operation gets four faults: pre-execution timeout, pre-execution rate limit, missing #, and lost final digit. Each write also gets a post-commit lost acknowledgement and a pre-execution timeout followed by a rate limit on attempt two. Gateway validation counts as an attempt. A malformed ID stays invalid until repaired. Controls have no fault. Thus (46 × 4 + 7 × 2) = 198 faulty episodes plus 46 controls per policy. Use `--partition train --out dev` only for a different, separately labeled run.
- Offline: up to three tool attempts (sensitivity: two), zero additional model calls in all arms. Plain retry blindly repeats. Typed feedback uses a deterministic status-to-action rule. Bounded repair verifies an uncertain update and stops if verification fails. Both error-aware rules refuse to guess a lost digit. An operation succeeds on an observed exact target response plus correct state. Duplicate-free recovery also requires no duplicate executions or undesired writes. Duplicates count successful commits beyond one, not monetary charges. Unwanted writes capture mutation on read or wrong final state after a write. Restricted action space makes zero unintended writes unsurprising.
- `results/comparison.csv`: confirmed and duplicate-free recovery, duplicate counts, tool cost (all attempts divided by confirmed recoveries; blank if none), and counts by fault. `results/failure_classes.csv` and `audit.json`: archival labels. `results/replay.jsonl`: one record per policy episode including calls, visible status, decision, commit events and state digests. Tool responses are hashed instead of reprinting order data; replay reconstructs them. `run.json` records runtime excluding loading and summary. `cluster_bootstrap.csv` resamples 39 task IDs with replacement 5,000 times, keeping their scenarios together. Percentiles describe composition sensitivity, not uncertainty over unseen models. `results/cap2/` is the lower-budget ablation. The case mix is imposed; frequencies are not field estimates.

## Audit trail and costs

- The pinned settings for the online study are in `online/plan.json`. `online/requests.jsonl` contains reservations, timestamped request bodies, replies and token usage. `online/replay.jsonl` includes all 732 episode records. `online/progress.json` records active seconds and usage. The plain policy always retries, the typed arm uses a constrained proposal, and the bounded arm enforces read-back and format checks. Neither model sees a hidden fault label. `online/comparison.csv` is the failure-class table. `online/model_cost.csv` accounts for model spend separately. `online/paired_changes.csv` records gains and regressions for every arm pair.
- The two feedback policies send distinct requests. The same system instruction specifies four choices and warns about timeouts and missing digits. `online/decisions.csv` compares proposed actions with executed decisions. `verify_online.py` enumerates the allowed actions at each decision. If all four would lead to the same action under the bounded rules, it bypasses the model. It reuses the saved answer everywhere else and requires identical tool traces, side effects and outcomes. `online/gating.csv` and `gating.json` describe this **offline counterfactual**. It does not change the original bill.
- Online estimates use [SiliconFlow's uncached daytime prices](https://www.siliconflow.cn/models/deepseek-ai%2FDeepSeek-V4.1-Flash) of 2 CNY per million prompt tokens and 8 CNY per million completion tokens on December 15, 2026. Savings from caching are excluded. Provider charges may differ. Incremental costs exclude the shared initial proposal, full dialogue baselines, simulated customer, grader and local compute. The reservation ledger is a conservative upper estimate under the stated prices and a 2,048-input / 128-output envelope. At 880 attempts the maximum reserved is 4.5056 CNY. Each compact request body is limited to 1,400 bytes, with a check on reported usage. The total reservation limit includes failed transport attempts.
- `inputs/replication.json` mirrors the archive schema. Regenerate with `"$PY" extract.py research/results_siliconflow/exploration --out inputs/replication.json` only from the original complete exports. Then `"$PY" paired_audit.py --out audit-copy` rechecks the pair counts and exact two-sided McNemar test. The two runs are descriptive. The older judge is unknown. No task scores are imputed.
- `research/evidence.py` is a separate optional dialogue guard. With raw exports available, `"$PY" check_evidence.py --source research/results_siliconflow/exploration --out guard-copy` tests its actual behavior on assistant turns. With no raw dialogues, `"$PY" check_evidence.py` checks all 50 products and synthetic edge cases. `results/replication/guard.json` contains reduced checks from the replication. Full guarded dialogues have not been run. This feature is outside the two-tool A4 experiment.

- `audit_db.py RAW_FOLDER --out fields.csv` runs actual and reference mutations on separate copies of the retail database and asserts that the resulting verdicts match recorded DB checks for failed dialogues. Output in `results/db_fields.csv` and `results/replication/db_fields.csv` excludes personal details. See `results/replication/review.csv` for the English qualitative review. Running this particular check from scratch requires the original dialogues.
- `"$PY" validate_reads.py` checks the follow-up offline. The additional results and full request and replay logs live in `validation/`. Its billable POSIX mode is tied to the completed main ledger and shares the same 880-attempt cap. It cannot create a new ledger by running the packaged data again. `"$PY" reproduce.py` includes all three result families.

## Optional online stages with API charges

Use your own SiliconFlow China API key and start the interactive launcher with `"$PY" launch.py`. The preflight requests only the model list, without a chat completion. A model listing does not guarantee available credit. Billing begins only after you select an experiment and confirm RUN in this launcher. The direct commands below bypass that extra confirmation.

- **Reported online study**. `"$PY" online_study.py` verifies the frozen traces offline. The POSIX command `"$PY" online_study.py --run` resumes the existing ledger and issues zero requests if all 732 records are present. For an independent, separately funded run use a clean project copy without an online output directory. Never delete or replace the active ledger to reset the spending limit. A full run allows up to 792 decisions and 880 total transport attempts. Keys are entered with hidden terminal input. Do not store keys in notebooks or logs.
- **Small earlier pilot launcher**: `"$PY" experiment.py --live --task 17 --out live-17`. This uses the OpenAI-compatible chat-completions endpoint directly. A typed proposal is one of retry, normalize, verify or stop. Bounded repair overrides that proposal on ambiguous writes, failed verification, a verified old address or a format error. Plain retry is fixed. Each policy has a ceiling of two model requests and three tool attempts per episode; plain retry uses no fresh model calls. One task with a read and a write has at most 40 model requests; omit the task filter for at most 792. The request contains an operation name, order ID, status, verification flag and remaining budget, not an entire dialogue. Temperature 0, maximum 128 output tokens, thinking off. Each JSONL record stores the requests, text replies and provider usage. Transport failures abort the batch and are not task failures. Use a new output directory. Report model usage and costs separately; the tool-only costs in the paper are not API prices.
- **Original dialogue comparison**: `"$PY" research/explore.py --num-tasks 1` for a smoke run; `"$PY" research/compare.py --num-tasks 114 --repeats 1` for 342 paid dialogue runs. See research/README.md. Each dialogue can involve many completions. The simulation, user, and language judges use the same provider model for new runs. API version drift and sampling can change results.
- Use only a SiliconFlow China key. The launcher passes the token unchanged after trimming outer whitespace. It does not require a specific prefix. Authentication and model visibility depend on the provider's response. Keep .env files, unredacted diagnostics and raw dialogue logs out of version control. Only the controlled, restricted recovery prompts and replies are distributed.

## Data and acknowledgments

This project uses the Retail environment from [τ²-bench](https://github.com/sierra-research/tau2-bench/tree/d92229001ad574251e4696545abcae1e74c3edaf). See [TAU-BENCH-LICENSE](TAU-BENCH-LICENSE) for the upstream license. The study follows [Track A4 of the course project](https://nlp-course-cuhksz.github.io/final-project.html#A4).

The paper's Tables 2 and 3 use the [main online results](online/). Table 4 uses the [offline replay](online/read_repair.json). Table 5 uses the [read-only follow-up](validation/comparison.csv). The [failure review in Chinese](失败复盘.md) describes the original dialogue failures.
