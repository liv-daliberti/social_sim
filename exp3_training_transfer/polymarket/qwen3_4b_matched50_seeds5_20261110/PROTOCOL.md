# Qwen3-4B: five-seed extension of matched 50-round experiment

The user requested two additional seeds, 45 and 46, after seeing results from
seeds 42, 43, 44. This is an exploratory sample-size extension, not a new
confirmatory study. Include all five seeds without selecting by performance.

Original campaign: /n/fs/resemble/social_sim/exp3_training_transfer/polymarket/qwen3_4b_matched50_20261109. Its registration, results and sources remain
unchanged. Reuse its base evaluation and complete 50-round trajectories for
42, 43, 44, together with both their checkpoint evaluations. Validate reused
outputs against their original registration and manifest, and new outputs
against this registration. Preserve all raw responses and checkpoint hashes.

New seeds 45 and 46 start from the same pinned base, using identical training
arguments, dataset, template and hardware topology as the original campaign.
Each run is uninterrupted: 50 rounds, 800 prompt presentations, 6400 responses,
400 optimizer updates; checkpoints 25/50 and tensor-identical final 51.
Evaluate both checkpoints using the original frozen 316-market evidence task
and historical test1024/scale318 tasks, identical decoding and scoring rules.
No additional base evaluation is needed.

Compute equal-weight five-seed estimates versus base at each checkpoint and
matched 50-minus-25 differences, per seed and averaged over five. Preserve
family-cluster bootstrap intervals conditional on these five seeds. No
sequential-look or cross-model adjustment; do not label results confirmatory.
New analysis outputs live here; original three-seed analysis stays intact.

Scheduling: the four new 4B/8B training runs precede pending 32B and 72B entry
jobs. Larger models are released after all four training attempts terminate
(afterany), including failure, to avoid permanent dependency failure. Existing
internal dependencies are preserved. No running job is interrupted.
