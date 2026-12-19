# Fixed-history evidence updating

See [PROTOCOL.md](PROTOCOL.md) for the planned 318-market, three-model study.
This directory is independent of existing paper results. Materials are complete:
**316 eligible markets, 948 AI-reviewed reports, and 1,580 branch prompts**. Two
original-context defects were excluded under the user-approved input-only rule.
The materials and complete twelve-system roster are frozen. Forecasts run
independently for each available base or completed seed; unfinished seeds wait
only for their own training job. Final analysis waits for all twelve systems.
See [INCREMENTAL_PROTOCOL.md](INCREMENTAL_PROTOCOL.md).

Release: `artifacts/reviewed_materials_20261106/`. Its manifest records hashes of
the accepted packets, prompts, exclusions, and generation/review receipts.
Reviews are explicitly AI-only, with no independent human-validation claim.

The original-weight recovery audit found no matching copies. The user then
authorized the separate `../reproduction_20261106/` campaign. The incremental
runner freezes all nine training-job identities up front and verifies each final
adapter when that seed starts. It requires the original seeds, completed
300-round training, verified weight hashes, and pinned reproduction bases.
The older all-adapter compiler remains available below for batch execution.

## Preparation and material review

From the repository root:

```bash
python exp3_training_transfer/polymarket/fixed_history/study.py prepare \
  --out exp3_training_transfer/polymarket/fixed_history/artifacts/preparation_20261106
```

The output contains 318 outcome-blinded generation requests, an empty material
template, and a model inventory with expected hashes. `prepare` refuses to
overwrite previous outputs. `generation_inputs.jsonl` is appropriate input to a
separate offline generator. Do not pass the original task JSONL to a generator:
it contains outcomes. No external generation API is called by this workflow.

Copy the packet template to a new file, populate the three reports per market,
and record the actual review provenance and assessments. Template blanks are not
materials. Record reviewer direction as increase/decrease/unchanged, `novel:true`,
and `announces_resolution:false` for each accepted branch. Do not mark a review
complete merely because a generator emitted a rationale. The final artifact must
cover all 318 markets exactly once. Preserve initial candidates and amendments.

```bash
python exp3_training_transfer/polymarket/fixed_history/study.py compile \
  --packets /absolute/path/to/reviewed_packets.jsonl \
  --out /absolute/path/to/frozen_design
```

## Restored checkpoints and inference

The historical scale result reports are the authority for adapter identities.
The initial inventory found all nine selected original weight files missing.
Restored files may live elsewhere: supply a JSON object mapping `42`, `43`, `44`
to directories via `--adapters-json`. Their weight hashes must match exactly.
Supply the original local base snapshot with `--model`; this runner never
downloads models or silently changes checkpoints. Inspect provenance before
freezing and launching the restored model snapshot.

For each of `qwen3_4b`, `qwen3_8b`, `llama3_1_8b`, run on an allocated GPU using
the repository's `.runtime/oat_conda/bin/python` and `.runtime/oat_env.sh`:

```bash
python exp3_training_transfer/polymarket/fixed_history/run.py \
  --plan /absolute/path/to/frozen_design --model-key qwen3_4b \
  --model /absolute/path/to/original/base/snapshot \
  --adapters-json /absolute/path/to/restored_seed_paths.json \
  --out /absolute/path/to/results/qwen3_4b --dry-run
```

Remove `--dry-run` only after materials and model provenance are frozen. The
runner handles base plus all three adapters. It records raw draws and exact
provenance, saves each batch, and resumes missing branches without replacing
valid or invalid model responses. Infrastructure-interrupted batches without
saved responses can be rerun and must be disclosed. Use an exclusive output
directory per model; concurrent writers to the same output are unsupported.

## Analysis and tests

```bash
python exp3_training_transfer/polymarket/fixed_history/analyze.py \
  --plan /absolute/path/to/frozen_design --results /absolute/path/to/results \
  --out /absolute/path/to/analysis.json
python -m pytest -q exp3_training_transfer/polymarket/fixed_history/tests
```

Missing planned forecasts fail directional success, and missing control
measurements prevent stability claims. The JSON reports individual seeds,
trained-minus-base contrasts, family bootstrap intervals, threshold sensitivity,
control movement, conditional sign accuracy, and the sensitivity ratio.
There is intentionally no Brier score against historical settlements under
hypothetical news.


## AI-only materials workflow (November 6)

The user selected explicitly disclosed AI-only review. See
[MATERIALS_METHOD.md](MATERIALS_METHOD.md) and `materials.py` for outcome-blinded
generation, a separate review with intended directions withheld, preserved
revision history, and acceptance of the complete 318-market roster only.
Generated drafts are not automatically reviewed materials. API access must be
configured before execution; target-model inference is a separate gated step.


## Older all-adapter batch route

```bash
python exp3_training_transfer/polymarket/fixed_history/study.py compile \
  --packets exp3_training_transfer/polymarket/fixed_history/artifacts/reviewed_materials_20261106/reviewed_packets.jsonl \
  --exclusions-json exp3_training_transfer/polymarket/fixed_history/artifacts/reviewed_materials_20261106/exclusions.json \
  --replication-20261106 \
  --out exp3_training_transfer/polymarket/fixed_history/artifacts/frozen_design_20261106
```

The release's `plan_preview.jsonl` is a validated material preview, not a
model-bound frozen design. The compiler must verify all nine final adapters
before the inference runner can use it. The amended denominator is 316 markets;
planned forecast count is 94,800. Original paper results remain unchanged.


## Active incremental execution (November 6)

`incremental.py` freezes and validates the shared design, runs a single system,
and assembles the complete final comparison. `submit_incremental.py` submitted
twelve GPU jobs and one dependent analysis job. Submission receipts preserve
job IDs and commands. Completed training jobs are verified directly; unfinished
ones receive their own Slurm `afterok` dependency.

- Frozen plan: `artifacts/frozen_incremental_20261106/`.
- Per-system outputs and logs: `artifacts/incremental_results_20261106/`.
- Submission ledger: `artifacts/incremental_results_20261106/submission.json`.
- Final analysis: `artifacts/incremental_results_20261106/analysis.json` when all
  twelve systems finish.

Each system collects 7,900 draws across 1,580 branch prompts. The full roster is
94,800 draws. Responses, including invalid parses, are preserved without
replacement. Thirty-one targeted and existing tests passed before submission.
