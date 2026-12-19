# Qwen2.5-72B: fresh 50-round runs with matched checkpoints

The user cancelled the separate 25-round campaign on November 10 and requested
50-round 72B runs only. Seeds 42, 43 and 44 start from the pinned original
Qwen/Qwen2.5-72B-Instruct revision 495f39366efef23836d0cfae4fbe635880d2be31.
The failed 25-round seed42 adapter is excluded and never resumed.

Train 50 uninterrupted rounds: 800 prompt presentations, 6400 generated
responses, 400 policy SGD updates. Retain checkpoints25 and50 from this same
trajectory and final51; require tensor equality between50 and51. There are no
separate 25-round training jobs. Preserve original 4800-presentation schedule,
learning-rate horizon, DrGRPO Brier reward, LoRA32/64, learning rate1e-6,
global rollout and training batch16, eight responses per prompt, temperature1.3,
max128 tokens and native auto chat template.

Training uses eight A100 GPUs on node302: actor TP4 and four ZeRO3 learners.
Each learner receives four prompts times eight responses =32 samples per round.
Set pi_buffer_maxlen_per_device=32, not64. The old64 buffer retained the previous
round, yielding8+24*16=392 updates over25 rounds; the original verifier correctly
rejected it. A32 buffer replaces the entire previous rollout and restores eight
updates per round. Original source files and failed outputs remain preserved.
No shared runtime source changes. All three seeds use the corrected setting.

Require counters and finite nonzero adapter checks before inference. Evaluate
base and each seed's checkpoints25 and50 on the frozen316-market evidence test
(five branches, five draws) and separate1024/318-market historical tests.
Inference uses eight A5000 GPUs, TP8, native template, isolated compiler caches.
Train seeds sequentially; inference is serialized within this campaign. Jobs
compete normally with the independent Qwen3 matched50 campaign; neither waits
for the other campaign's results. No changes to running Qwen3 jobs.

Report within-run50-minus25 and each checkpoint versus base with family-bootstrap
95% intervals conditional on the three seeds. Preserve zero/invalid failures,
1pp/3pp thresholds and irrelevant/repeated controls. This is exploratory and a
cross-generation comparison, not a pure parameter-scaling or confirmatory claim.
