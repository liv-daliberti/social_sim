# Qwen3-32B experiment

**Interim evaluation requested November 8:** Immutable rolling-adapter snapshots
were captured and verified for seed42 step19 and seed43 step11. Job **32157529**
evaluates both historical cohorts first and then the full frozen evidence
instrument (21,028 forecasts), with results under `interim_20261108/`. The
different steps are reported separately as exploratory interim looks; final
step301 remains the planned endpoint. Source and adapter hashes are enforced.
Node105 is DOWN, so this job uses the same four-A5000 configuration via allcs/cs.
Final evaluations were also rerouted: **32157580/32157581/32157582**; the existing
final analyzer now depends on these jobs and validates the already-completed
base artifacts. Training was not interrupted or changed.

**User-directed full-training start, November 8:** The user accepted the
partial repaired canary and explicitly requested starting full training now.
Canary 32154369 was stopped with nine completed rounds logged (later-round
activity and adapter files retained), without claiming completion of the
16-round validation. Node-local Ray diagnostics were preserved first. The
canary dependencies were removed from full seeds **32154370/32154371**;
seed **32154372** still follows seed42. All full-run scientific settings,
pinned-base starts, the Ray ownership repair, and evaluation dependencies remain
unchanged. See `user_early_canary_acceptance_20261108.json` and receipts.

**November 8 Ray ownership repair (current):** A100 full jobs 32149630 and
32149631 failed after two and roughly six learning rounds, respectively, with
Ray control-service loss immediately after adapter synchronization. The fatal
supervisor stopped both allocations. Earlier statements that moving hardware
would solve the failure are superseded by this investigation.

A reproducible lifetime defect was found: the installed Ray service launcher
uses Linux `PR_SET_PDEATHSIG(SIGKILL)` while initializing from a transient
Courier RPC thread. Linux ties this to the creating thread's lifetime. An
installed-launcher test reproduced exit -9 when that thread exited; the
persistent-owner version survived. A real disposable Ray cluster also remained
alive after its requesting thread exited. Historical signal sender/thread-exit
traces were not captured, so this is a reproduced defect strongly consistent
with the failures, pending GPU confirmation.

The campaign-local trainer now routes `ray.init` through a single persistent
owner thread. Shared trainer and installed libraries are unchanged. A longer
**16-round canary 32154369** on node302 gates full seeds
**32154370/32154371/32154372** and the existing evaluations. Failed attempts
remain intact. Ray service logs and cgroup counters are now copied before
allocation teardown. See `ray_owner_amendment_20261108.json`,
`ray_thread_lifetime_test_20261108.json`, `ray_owner_live_cluster_test_20261108.json`,
and `ray_owner_submission_20261108.json`.

**November 8 node302 priority move:** User explicitly requested superseding
node302's current experiments. Wikispeedia job **32149129** was requeued and
held after verifying all eight step-77 recovery checkpoint containers. The
handoff is recorded in `node302_handoff_20261108.json`; checkpoints remain in place.

A100 canary **32149629** is running on node302. Full seeds 42/43/44 are
**32149630/32149631/32149632**, gated on successful A100 verification. Seeds 42
and 43 may run concurrently with four A100s each; seed 44 follows seed 42.
The A6000 replacements were cancelled and their artifacts retained. Inference
dependencies now point to the A100 full runs. Scientific settings remain frozen;
execution uses the original A100 actor utilization (0.85), reentrant checkpointing,
short job-local temp paths, adapter normalization, and fatal-error supervision.
See `node302_amendment_20261108.json` and `node302_submission_20261108.json`.

**November 8 runtime recovery:** Full seed 42 job 32143924 started at 07:04 ET
on node207 but lost its Ray GCS process after roughly eight rounds. Its actor
failed to reconnect and a learner timed out; the allocation remained RUNNING
without progress. Node-local Ray logs and zero-OOM cgroup counters were saved
under the attempt's `failure_diagnostics_20261108/`. Root cause is unconfirmed.
The failed attempt is retained and was cancelled after diagnostics collection.

Replacement seeds 42/43/44 are **32149565/32149566/32149567**. Each starts from
the pinned base with unchanged scientific settings, uses a 72-hour request
(the observed ~665 seconds/round implies ~55 hours before overhead), and adds
a tested supervisor that exits on fatal GCS loss or Gloo timeout. This is a
recovery attempt, not evidence that the underlying GCS failure is fixed.
Existing inference jobs now depend on these replacements. See
`runtime_recovery_amendment_20261108.json`,
`runtime_recovery_submission_20261108.json`, and durable receipts.

**Canary passed after format recovery:** GPU job 32143265 completed two rounds
(256 rollout samples, 16 optimizer steps) on four A6000s. The final verifier
initially rejected its `.bin` adapter because it expects `.safetensors`.
Lossless conversion preserved all 896 tensors exactly; the original verifier
now passes, including finite tensors and nonzero learned LoRA B weights.
See `adapter_format_amendment.json` and the canary `completion.json`.
CPU verification gate **32143923** has been released; full seeds 42/43/44
are **32143924/32143925/32143926**, with format normalization included.
Inference jobs retain their IDs and now depend on these full runs.

**Ray startup recovery:** Canary 32142962 failed before training because its Ray
UNIX socket pathname exceeded 107 bytes; it was cancelled after remaining alive
with the fatal initialization error. The shorter job-local temporary path passes
a representative socket-bind check (85 bytes). Active canary **32143265**;
full seeds 42/43/44 **32143266/32143267/32143268**.
See `ray_tmp_amendment.json`, `ray_tmp_submission.json`, and `submission.json`.
Full training still requires successful canary verification.

**November 7 A6000 update:** The 65.5 GB model download and all base evaluations
are complete. Base paired evidence-direction success is 233/316 (73.7%).
Training moved to four A6000 GPUs: canary **32142962** (mltheory/all, 1 hour),
then full seeds 42/43/44 **32142963/32142965/32142966** (allcs/cs, 30 hours each).
Existing inference and analysis jobs retain their IDs with updated dependencies.
The queued A100 training jobs and unsuccessful A6000 routing attempts were
cancelled before starting. See `a6000_amendment.json`,
`a6000_policy_amendment.json`, and the active `submission.json`; previous
ledgers and receipts are retained. Cluster policy routes by account and walltime,
regardless of explicit partition/QoS, and prohibits changes after submission.
The initial partition/QoS explanations in earlier receipts were superseded by
the policy amendment after reading `/etc/slurm/job_submit.lua`.

The execution amendment uses actor memory utilization 0.78 and reentrant
activation checkpointing from the prior A6000 recipe. All scientific settings
remain frozen; successful canary verification gates full training. Full runs
use the user's existing allcs account association for access to A6000 nodes.

## Original submission (historical record)

**Download recovery:** initial preparation job 32142244 failed after three
interrupted HTTP transfers. Recovery job **32142404** resumes the retained
partial files in 32 MiB ranges with per-range retries and unchanged upstream
SHA256 verification. Canary 32142245 and base inference 32142249 now depend on
32142404. The other job IDs remain unchanged. See
`preparation_recovery_amendment.json` and `preparation_recovery_submission.json`.

Submitted November 7, 2026, following the user's explicit selection of the same
Qwen3 generation as Qwen3-8B. Uses non-thinking mode throughout. The superseded
Qwen2.5-72B jobs 32142186–32142195 were all cancelled; no training had started.

Model: `Qwen/Qwen3-32B`, pinned revision
`9216db5781bf21249d130ec9da846c4624c16137`.
See [PROTOCOL.md](PROTOCOL.md) for the frozen design.

| Stage | Slurm job |
|---|---:|
| Download and verify base | 32142244 |
| Infrastructure canary | 32142245 |
| Train seed 42 | 32142246 |
| Train seed 43 | 32142247 |
| Train seed 44 | 32142248 |
| Base updating + historical evaluations | 32142249 |
| Seed 42 updating + historical evaluations | 32142250 |
| Seed 43 updating + historical evaluations | 32142251 |
| Seed 44 updating + historical evaluations | 32142252 |
| Final analysis | 32142253 |

The three full runs require a successful canary. Each system gets the same
316-market news-updating test plus the 1,024-market and 318-market historical
evaluations. Totals: 31,600 updating draws and 10,456 historical forecasts.
Final analysis requires base plus all three seeds and writes `results/analysis.json`.

Training requests four A100 GPUs on node302 (two actor, two learner); inference
requests four A5000 GPUs on node105. The global batch and sample budget match
the Qwen3-8B reproduction. Both are Qwen3 non-thinking models, but the larger
model uses tensor parallelism and ZeRO-3; the comparison remains exploratory.

All 34 CPU tests passed. Python compilation, shell syntax, and dependency graph
checks passed. Official pinned metadata lists 17 weight files totaling
65,524,328,560 bytes. Preparation verifies downloaded hashes; preflight validates
token lengths and data; the canary verifies progress and finite nonzero adapters.
GPU execution is not yet validated at submission.

Read `submission.json`, durable `submission_receipts.jsonl`, Slurm, and `logs/`
for execution status. Registered sources must not be edited in place; preserve
separate amendments and recovery records when needed. Other experiments and
their outputs were not changed by this switch.
