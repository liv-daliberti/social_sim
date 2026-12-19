# Twenty-five-round training comparison

User requested Qwen3-4B, Qwen3-8B and Llama-3.1-8B, seeds42/43/44, each trained for25 rollout rounds from the pinned base. This supersedes the nine pending300-round trajectory replays, not existing results or active32B training.

Preserve the original full4800-presentation dataset, seeded shuffle, scheduler horizon, optimizer, reward, LoRA, decoding, templates and hardware. In each campaign-local archived trainer, replace the disabled query budget with3199. The existing runtime stops when response queries exceed this limit:25 batches ×16 prompts ×8 samples =3200 responses, or400 prompt presentations. Each run performs200 optimizer steps. There are no changes to shared runtime or original trainers.

Save step25 and final26; require byte-identical weights, exactly25 learning rounds and200 optimizer steps before any evaluation. Evaluate step25. This numbering follows the existing OAT final-save convention and is not26 rounds. This is a separate short-training lineage, not recovered original weights.

All nine runs are included. Fixed-history evidence test:316 markets, five independent branches, five draws; own-checkpoint no-news subtraction; paired updating failure and1pp/3pp sensitivity; irrelevant/repeated control movement and2pp tolerance. Historical tests:1024 greedy and318 five-draw forecasts with the established settings. Reuse verified original base/full-training news and matched-hardware historical outputs for comparison. No Brier score is assigned to hypothetical evidence against historical settlements.

No checkpoint selection or training changes based on these reused holdouts. Analyses are exploratory, with descriptive family-bootstrap intervals. The endpoint is fixed at25 rounds. Training waits for the current32B runs to complete, preserving their priority; inference is limited to two concurrent jobs.
