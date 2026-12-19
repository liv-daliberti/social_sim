# Qwen3-14B: five-seed extension, November 11, 2026

User requests two additional seeds, 45 and 46, prioritized over the cancelled
32B rerun. This is exploratory: earlier three-seed results have been inspected.

Reuse the original base and seeds 42–44 outputs. Freeze all original raw
responses, historical forecasts, completion and provenance receipts. Their
trained weights were previously deleted with user approval; reused outputs
are validated from frozen hashes and original completed checkpoint receipts,
not a claim that the deleted weights were rehashed. Only seeds 45/46 may run
new inference. New adapters require full live hash, finite tensor and counter
verification. No original results or checkpoints are modified.

New seeds start from the identical pinned Qwen3-14B base, same dataset/order,
prompt template, runtime trainer and hyperparameters, 4 A100 GPUs (2 actor
TP ranks and 2 ZeRO-3 learner ranks) on node302. Replay is 64 per learner rank,
128 total. 50 rounds = 400 optimizer updates = 800 prompt presentations and
6400 sampled responses; retain checkpoints 25, 50 and tensor-identical final
51. The 4800-presentation scheduler horizon is unchanged. No warm-start.

Both checkpoints receive the same evaluation as original seeds: 316 questions
× five evidence branches × five response draws, 1024 historical questions
with greedy forecasting, and 318 historical markets with five draws. Use two
A5000 GPUs and identical decoding. Reuse the completed base evaluation.

Run seeds 45/46 after CPU-only pinned-input checks. Queue round-50 evaluation
first for each new seed, then round-25 evaluation, then combined five-seed
analysis. The 32B rerun was cancelled; these new runs have no dependency on
any other experiment campaign. Normal cluster scheduling still applies.

Report equal-weight five-seed results and within-trajectory 25/50 comparisons.
No selection by observed performance. Keep all existing results and logs.
