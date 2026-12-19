# Checkpoint trajectory evaluation

This exploratory follow-up evaluates Qwen3-4B, Qwen3-8B and Llama-3.1-8B, all three seeds, to test for changes in evidence responsiveness over training.

- Original runs retain distinct steps250 and301; step300 is byte-identical to301. Earlier weights were rotated out.
- `development_curve.csv`, `.json`, `.png`, and `.pdf` contain all126 saved development evaluations from the original nine runs. Loss is1-minus reward, with invalid predictions assigned loss1.
- Original step250 news evaluation is newly scheduled. Original base/final news outputs are reused with verified provenance. Historical base/250/final forecasts use matched evaluation hardware and settings.
- Nine separate training replays preserve every25-round checkpoint. The evaluation grid is25,50,100,150,200,250,301. Replays are not presented as recovered original weights.
- `submission.json` records all jobs and dependencies. Replays wait for all current32B training jobs; retained-checkpoint evaluation waits for the32B midpoint job. Evaluation concurrency is limited to two GPUs per stage.
- `summaries/` holds per-checkpoint outputs as they finish and dependent full-curve summaries. Missing evaluations remain pending; no checkpoint selection on these reused holdouts.

The current development curves show late regression in some seeds, especially Qwen8B seeds42/43 and Llama seed44, but no uniform collapse. Qwen8B seed44 is close to its minimum development loss despite weak final evidence updating. The news-response curves are needed to distinguish these behaviors.

See `PROTOCOL.md`, `manifest.json`, and `checkpoint_inventory.json` for frozen design and provenance.
