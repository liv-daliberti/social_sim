# Qwen2.5-72B extension, November 7, 2026

The user requested an approximately 70B Qwen after reviewing Qwen3-8B results.
Use the public dense `Qwen/Qwen2.5-72B-Instruct` checkpoint, pinned to revision
`495f39366efef23836d0cfae4fbe635880d2be31`. This is exploratory: both size and
model generation differ from Qwen3-8B. It does not isolate a size effect.

Train all three seeds 42/43/44 on the unchanged 1,736-market, 4,800-presentation
schedule with the original 512-market development set. Preserve settlement-Brier
reward, Dr. GRPO, rank-32/alpha-64 LoRA, AdamW, learning rate 1e-6, global batch
16, eight samples per prompt, temperature 1.3/top-p 1, and 300 rollout rounds.
Use the native instruct chat template for training and evaluation. The inherited
training prompts contain `/no_think`; no prompt text is edited. The inherited
OAT rollout engine initializes its own sampling RNG from wall-clock time; the
registered seeds control learner/data initialization and do not imply identical
rollouts across repetitions. Preserve the engine configuration in logs.

Training uses eight A100 80GB GPUs: four tensor-parallel actor GPUs and four
ZeRO-3 learner GPUs. Each learner receives four prompts and retains 32 samples,
maintaining the global batch and rollout counts. Use bfloat16, gradient
checkpointing, adapter-only synchronization, eager execution, and disabled custom
all-reduce. A two-round infrastructure canary must create a finite, nonzero
adapter and pass completion checks before any full training starts. Canary
forecast accuracy is not a selection criterion. Full seeds start from base,
run serially, and use the final step-301 adapter, regardless of scores.

Pin and hash the base files; compare weight hashes with upstream LFS metadata.
Download through HTTP with Xet disabled, bounded request timeouts, and retained
partial files. Freeze source hashes before execution. No parent experiment,
materials, or shared runtime file is changed by this campaign.

Evaluate the same immutable 316-market/948-report materials release with all
1,580 prompts and the original five-draw decoding (temperature .7, top-p .8,
top-k 20, max tokens 128, seed 20261106). Base and all three seeds collect
7,900 draws each: 31,600 total. Use eight A5000 GPUs, tensor parallelism 8,
bfloat16 without quantization, context 4096, batch 8, and at most 32 sequences.
Check prompt lengths and forbid truncation. Preserve every response, including
invalid ones. Never replace a completed system or choose a seed by its results.
Report both all-market paired success and conditional direction accuracy,
movement magnitudes, threshold sensitivity, and control movement. All three
seeds are required for final analysis. Inherited multiple-comparison intervals
do not turn this post-result extension into confirmatory evidence.

Also evaluate each system on the original 1,024-market test with greedy decoding
and the 318-market scale holdout with the original five-draw settings and seed
20260824. Keep these historical-settlement Brier results separate from
hypothetical-news updating. Use the frozen market and Platt baselines and family
bootstrap contrasts. These are previously evaluated sets, not a fresh holdout.
No old Qwen2.5-72B trained endpoint is claimed or substituted.

Each system's historical evaluation follows its updating evaluation in the same
scheduled GPU job. Both sets of outputs are checkpoint-bound and resumable only
from saved records. Unrecorded interrupted batches require an explicit recovery
record. Final analysis waits for all four systems. Submission receipts preserve
every job ID. Existing jobs are not interrupted; large GPU requests may queue.
