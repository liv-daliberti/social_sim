# Qwen3-32B extension, November 7, 2026

The user explicitly selected Qwen3-32B to retain the Qwen3 generation when
comparing with the reproduced Qwen3-8B models. This supersedes the queued
Qwen2.5-72B campaign, whose ten jobs were cancelled before any training began.
Use `Qwen/Qwen3-32B` revision `9216db5781bf21249d130ec9da846c4624c16137`.
This is an exploratory size comparison chosen after seeing Qwen3-8B results;
it is not a preregistered confirmatory replication.

Train all seeds 42/43/44 from the pinned base on the unchanged 1,736-market,
4,800-presentation schedule and 512-market development set. Retain settlement-
Brier reward, Dr. GRPO, AdamW, learning rate 1e-6, rank-32/alpha-64 LoRA, global
batch 16, eight responses per prompt, rollout temperature 1.3/top-p 1, and 300
rounds. Use `auto_no_think` in training, updating, and historical evaluation,
matching Qwen3-8B's non-thinking mode. No task text or evidence is changed.
The inherited OAT actor initializes its sampling RNG from wall-clock time;
the seeds govern learner/data initialization and do not guarantee identical
rollouts. Retain engine configuration and runtime source hashes.

Training uses four A100 80GB GPUs: two tensor-parallel actor GPUs and two ZeRO-3
learner GPUs. Each learner receives eight prompts and retains 64 samples,
preserving global batch 16 and 128 responses per round. Use bfloat16, gradient
checkpointing, adapter-only synchronization, eager execution, and disabled
custom all-reduce. The eight-billion-parameter reproduction used ZeRO-2 and
separate single-GPU actor/learner execution; disclose this topology difference.

A two-round infrastructure canary must finish optimization, synchronize its
policy, and save finite nonzero adapter weights before full runs start. Canary
forecast accuracy is not a selection criterion. Full seeds run serially from
base and use final step-301 adapters. Do not select or drop seeds by outcomes.
Pin and hash all base files, verify weights against upstream LFS hashes, and
freeze data, materials and source hashes before execution. Existing results
and shared runtime files remain separate and unchanged by this campaign.

Evaluate base and all three seeds on the frozen 316-market/948-report updating
release: 1,580 prompts and five draws per prompt, or 31,600 total draws. Preserve
temperature .7, top-p .8, top-k 20, max output tokens 128, and sampling seed
20261106. Inference uses four A5000 GPUs, tensor parallelism 4, bfloat16 without
quantization, context 4096, batch 8, and at most 32 active sequences. Check prompt
lengths and forbid truncation. Preserve invalid responses. Report all-market
paired success, conditional directional accuracy, movement magnitudes, threshold
sensitivity, control movement, and all per-seed estimates. Final analysis requires
all four systems; inherited adjusted intervals do not confer confirmatory status.

Each system also receives the original 1,024-market greedy historical evaluation
and the 318-market five-draw scale evaluation, with original decoding seed
20260824. Historical settlement-Brier results and frozen market/Platt comparisons
remain separate from hypothetical-news updating. These are previously evaluated
holdouts. This is a new A100 training lineage, not reuse or recovery of older
Qwen3-32B adapters. Both historical evaluations follow each system's updating run
in the same GPU allocation. Final analysis waits for every system to complete.

Save all raw responses and immutable provenance; never replace completed units.
Interrupted unsaved batches require documented recovery. Submission receipts
preserve all job IDs. Other experiments are not interrupted; GPU jobs may queue.
