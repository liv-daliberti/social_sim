# Qwen3-4B: matched 25-versus-50 checkpoints

User selected fresh uninterrupted 50-round runs because existing 25-round runs
saved adapters without optimizer state. Seeds 42, 43, 44 start from the pinned
original Qwen/Qwen3-4B-Instruct-2507 revision cdbee75f17c01a7cc42f958dc650907174af0554.
No adapter resume or optimizer reset. Preserve the 4800-presentation schedule
and LR horizon, global rollout batch16, eight draws, DrGRPO, LoRA32/64, lr1e-6,
and the original per-model training topology and template (biased_news).
Exactly 50 rounds = 800 prompt presentations = 6400 responses = 400 SGD steps.
Save checkpoints25 and50 and final51; 50 and51 must be tensor-identical.
Retain and evaluate both 25 and50 checkpoints from EACH NEW run. Previous
25-only results remain separate; new step25 need not be bitwise identical to
those runs. Changes in the within-run comparison reflect another25 rounds
without an optimizer restart. Do not combine old step25 with new step50.

The same frozen 316 markets x five evidence branches x five draws apply to
base and six trained checkpoints. Primary: supportive increase AND opposing
decrease relative to own none branch; zero/invalid count as failures. Report
1pp/3pp thresholds and irrelevant/repeated controls. Separate historical tests
on1024 and318 markets. Score hypothetical evidence only with the evidence
instrument, never with historical outcomes.

All training/evaluation allocations wait for the already queued25-round work,
including Qwen2.5-72B. Preparation can verify existing inputs beforehand.
Qwen2.5 remains at25 and is excluded from this four-size50-round experiment.
Evaluation uses isolated per-process compiler caches and the same inference
hardware for both checkpoints. New base evaluations are shared across the
paired checkpoints within this campaign.

Report per-seed differences and mean50-minus25 differences using matched
markets and family-bootstrap95% intervals, conditional on the three seeds.
Also report each checkpoint versus base. All findings are exploratory because
prior holdout results informed this extension. Do not claim pure parameter
scaling: 4B is Instruct-2507 and template/topology differ across sizes.
