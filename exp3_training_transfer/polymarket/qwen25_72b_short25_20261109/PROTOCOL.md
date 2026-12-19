# Qwen2.5-72B-Instruct: 25-round exploratory comparison

The user requested adding the large Qwen2.5 model after reviewing Qwen3 results.
Use Qwen/Qwen2.5-72B-Instruct, revision 495f39366efef23836d0cfae4fbe635880d2be31,
starting independently from original weights for seeds 42, 43, and 44.
This authorization supersedes the prior exclusion of older Qwen models for this
specific checkpoint. Preserve the existing four Qwen3 campaigns and results.

Exactly 25 rollout rounds: 400 prompt presentations, 3200 sampled responses,
200 policy SGD steps. Preserve the 4800-presentation schedule and learning-rate
horizon; stop at query count 3200. Checkpoints 25 and final 26 must have identical
tensors. Same frozen train/dev/test data, DrGRPO, LoRA rank32/alpha64, learning
rate1e-6, global batch16, eight samples per prompt, temperature1.3, max128 tokens.

Training requests eight A100 80GB GPUs on node302: one tensor-parallel actor on
four GPUs and four ZeRO3 learner ranks. Per-rank rollout batch4 preserves the
global rollout batch16 and the 200 SGD steps. No quantization. Use the model's
native chat template (`auto`) consistently for training and all evaluations.
Evaluation requests eight RTX A5000 GPUs on node105, tensor parallel8, bf16,
the frozen decoding settings, and separate per-process compiler caches with
spawn workers. This extends the cache recovery already validated for Qwen3.

Preparation verifies every weight shard against upstream checksums, frozen
dataset identity and order, and prompt lengths before training can start.
Training seeds run sequentially after preparation and the existing Qwen3
training allocations finish. Base evaluation waits for existing Qwen3 evaluation
allocations; trained evaluations run sequentially after their own training and
the previous evaluation. Failed scientific/preparation checks block dependents.

Evidence evaluation uses the same 316 eligible markets, five branches
(none/supportive/opposing/orthogonal/repeated), and five draws per branch.
Primary success requires supportive increase AND opposing decrease relative to
the same model's none branch; zero/invalid updates fail. Retain magnitude
thresholds and irrelevant/repeated controls. Separately evaluate historical
forecast accuracy on the 1024- and 318-market cohorts. Never score hypothetical
evidence against historical settlement outcomes.

Report all three seeds, their mean and exploratory family-bootstrap intervals.
The combined report labels this model separately as a cross-generation addition.
This is not a pure parameter-scaling experiment: model generation, native prompt
templates, and hardware topology differ. Earlier holdout outputs informed model
selection, so results and intervals are exploratory, without a confirmatory
cross-model or sequential-look claim. Preserve raw outputs and source hashes.
