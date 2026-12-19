# Qwen3-14B seeds 45–46: submitted November 11, 2026

The user authorized two additional 50-round seeds, prioritized over the 32B
rerun. Cancelled all 12 remaining q32-a6 jobs (32208970–32208981); its preparation
job 32208969 had completed. Results and logs retained. Cancellation receipt:
../qwen3_32b_a6000_matched50_20261111/cancellation_20261111.json.

New graph, released after frozen-input and archived-lineage verification:
- Prepare: 32210222 (pending scheduler priority at last check).
- Seed 45 full training: 32210223 (after preparation).
- Seed 46 full training: 32210224 (after preparation).
- Seed 45 evaluations: 32210225 (round 50), 32210226 (round 25).
- Seed 46 evaluations: 32210227 (round 50), 32210228 (round 25).
- Combined five-seed analysis: 32210229 (after all evaluations).

The trainer and pinned base manifest are byte-identical to the original 14B
campaign. Training requests the original four A100s; evaluations request two
A5000s. Python/shell syntax checks passed; frozen registration validation
passed; archived checkpoint receipts for seeds 42–44 at rounds 25/50 passed.
The original adapter weights were deleted earlier; only archived outputs are
reused. The new seeds require live checkpoint hashes and 400-update counters.

These are submitted jobs, not completed new results. Existing write-up tables
still correctly report three 14B seeds. Use submission.json for exact job
commands, dependencies and original seed job IDs. Do not submit duplicates.
