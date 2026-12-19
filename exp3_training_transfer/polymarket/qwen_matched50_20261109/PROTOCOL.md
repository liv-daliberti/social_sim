# Four Qwen3 sizes: fresh matched checkpoints at 25 and 50 rounds

Explicit user choice: rerun50 uninterrupted rounds, evaluating checkpoints25
and50 from each new trajectory. Existing25-round runs lack optimizer state;
do not resume with a fresh optimizer and do not substitute old25 checkpoints.

Qwen3 sizes4B,8B,14B,32B; seeds42,43,44: twelve new training runs,
twenty-four trained checkpoint evaluations and four base evaluations.
Qwen2.5-72B stays in its separate25-round experiment.

Reuse pinned base models, frozen data, 4800-presentation training schedule,
learning-rate horizon, and original model-specific training topologies.
Only increase stopping budget to50 rounds. Save/evaluate at25 and50.
The final checkpoint51 must match50 exactly. Each run uses800 prompt
presentations,6400 sampled responses and400 policy SGD updates.

All training and inference waits for the already queued Qwen3 and Qwen2.5
25-round analyses (jobs32175335 and32179308). Read-only input preparation
may run beforehand. Jobs use normal scheduling, with inference serialized
within each model. Failure of preparation/training blocks dependent inference.

For every checkpoint retain316-market evidence measurements (five branches,
five draws), and separate historical tests of1024 and318 markets. Analyze
both checkpoints against base and directly compare50 minus25 within each
seed, then average the three paired differences. Use market-family bootstrap
intervals, conditional on these seeds; preserve zero/invalid failures in the
primary denominator. Preserve1pp/3pp thresholds and irrelevant/repeated controls.

This is exploratory and selected after earlier holdout results. No causal
parameter-scaling, multiple-comparison-corrected or sequential-look claim.
4B uses Qwen3-4B-Instruct-2507/biased_news; other sizes use auto_no_think.
Existing results are retained separately and source hashes are frozen before
submission. Source-code and input checks must pass before GPU execution.
