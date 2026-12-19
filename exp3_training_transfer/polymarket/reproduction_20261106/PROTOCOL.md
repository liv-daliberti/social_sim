# Exp. 4 checkpoint reproduction, November 6, 2026

The user authorized taking over node302 and reproducing the missing models if
the original adapters could not be recovered, followed by the fixed-history
evidence-updating study. Searches found no matches among 100 compatible local
adapters (18.2 GB), available filesystem snapshots, project archives, accessible
Hugging Face repositories, or 11 safetensors blobs retained in Git objects.
The original nine adapters are therefore currently unrecoverable from the
checked stores. Other Exp. 4 model families survive and are not being retrained.

This campaign is a new replication, not a replacement for frozen paper artifacts
or a claim of bit-identical recovery. It keeps the three requested model bases,
original seeds 42/43/44, original 1,736-market/4,800-presentation training schedule,
512-market development split, Brier reward, rank-32/alpha-64 LoRA, learning rate
1e-6, 300 rollout rounds, batch 16, eight rollouts per prompt, rollout temperature
1.3/top-p 1, and original model-specific prompt wrappers. Qwen3-4B uses the
original collocated single-GPU trainer; Qwen3-8B and Llama-3.1-8B use the original
separate actor/learner two-GPU arrangement. Hardware changes from A6000 to A100.
Upstream base revisions are pinned in prepare_models.py and predate training.

New short infrastructure canaries precede full runs. They test runtime operation
and valid checkpoint creation, not predictive improvement; no seed or model is
selected based on canary accuracy. Full runs use all three seeds per model.
Checkpoint saves are more frequent for recovery; final-step adapters remain
the endpoints. Save each new run under this campaign and retain checksums.

First reproduce the original 1,024-market endpoint evaluation and the 318-market
five-draw scale evaluation. Report new estimates beside frozen results and keep
the hardware/runtime/provenance differences explicit. Neither outcomes nor
held-out errors may guide retraining hyperparameters or seed selection.

The separate fixed_history/ protocol still governs new evidence construction,
review, and updating metrics. Its initial exact-original-adapter gate will need
an explicit new replication lineage before these new adapters can be ingested.
Do not silently substitute new hashes into the original scale manifests.

Node302 currently hosts the user's Wikispeedia job 32119916. Save its job
description and readable recovery-state inventory before requeueing it on hold;
do not delete its output or modify other users' jobs. The held job can be resumed
separately after this priority campaign, with its saved resume state checked.
