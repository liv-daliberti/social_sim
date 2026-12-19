# Training trajectory diagnostic — November 9, 2026

Exploratory follow-up motivated by completed fixed-history results. This tests whether evidence responsiveness changes over training, alongside development and historical-market forecast accuracy. It does not establish a mechanism by itself.

All three model families (Qwen3-4B, Qwen3-8B, Llama-3.1-8B), all seeds 42/43/44. Existing original checkpoints: 250 and 301; step300 is byte-identical to301 in all runs. Early original weights were rotated out by max_save_num=3. Raw 512-question development predictions remain available at 25-round intervals.

Replay the same frozen schedule, base snapshots, seeds, archived trainer sources, reward, optimizer, and training hyperparameters on A100 node302 after all Qwen3-32B training completes. Change only save frequency to25, retention to32, output paths, and isolated temporary directories. Replays are a separate lineage, not recovered original trajectories; nondeterminism may prevent exact matching. Retain all saved checkpoints permanently. Final replay checkpoints are evaluated too, to assess whether they reproduce the previous behavior.

Evaluate the fixed grid 25,50,100,150,200,250,301, plus existing bases. The final301 checkpoint represents the end of300 rounds. Reuse original base/final news forecasts after verifying hashes. Evaluate original250 news and rerun historical base/final/250 forecasts on the same A5000 runtime as all new historical evaluations, avoiding cross-hardware comparisons as the primary trajectory.

News: unchanged frozen316-market plan, five independent branches, five draws, matching prompt hashes and decoding. Primary paired directional success, zero/invalid fail; threshold sensitivity at1pp/3pp; irrelevant/repeated absolute movement with prespecified2pp interval criterion. Historical: unchanged1024-question greedy and318-market five-draw tests. Never score hypothetical news against historical settlements.

Report all seeds and the complete grid, separate original/replay lineages. Intervals are descriptive market-family bootstrap intervals without sequential-look correction. Do not select checkpoints on these reused test sets or claim an untouched holdout. Smaller-model evaluation follows the already queued32B midpoint evaluation; training is dependent on all current32B seeds completing. No active32B training is interrupted.

Development loss is1-minus mean recorded reward; invalid responses receive loss1. This equals Brier on valid forecasts but is not ordinary Brier if invalid responses occur. An early peak followed by deterioration would support an overtraining interpretation; improving forecasting with deteriorating evidence response instead indicates a transfer tradeoff. No causal mechanism is presumed.
