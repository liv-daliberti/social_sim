# Release audit — December 19, 2026

The target is the supplied final `forecasting-49.pdf`, identified by SHA-256 in
`policy.json`. The package is a local candidate for GitHub code and Hugging Face
data. The initial candidate was published to
https://github.com/liv-daliberti/social_sim and
https://huggingface.co/datasets/od2961/inductive-forecasting-data.
This follow-up fixes the manuscript checks, organizes four paper-aligned public
entry points, expands the supporting diagnostic data and adds a browsable results
index. Final-paper corrections are prepared for application to the final source.

## Verified

- Final updating changes and all nine confidence intervals reproduce from saved
  forecasts: 316 eligible questions, 221 connected families, seeds 42–46,
  five forecasts per condition, and 100,000 paired family bootstrap resamples.
  The actual output is saved in `updating_reproduction.json`.
- All eight cells of the current Qwen3-4B/8B transfer table reproduce from
  hash-verified endpoint scores, including the original 95% bounds and the
  90% bounds printed in the current manuscript.
- Corrected final Tables 1/22 are generated from the frozen five-seed authority;
  their numerical test independently reruns the 100,000-draw family bootstrap
  from saved forecasts. Replacement final-source text is in
  `paper/final_version_corrections.md`.
- All five Hugging Face configurations load with networking disabled: updating
  preview 5,688 rows; historical train 1,736; development 512; original test
  1,024; separate scale holdout 318. Each configuration uses its own schema.
- The additional default `paper_results` configuration loads 2,812 source-linked
  numerical rows across 15 analyses and 38 frozen result authorities. CSV and
  readable Markdown tables carry the same values; every source pointer and
  source hash is tested. Confidence levels are explicitly labeled.
- The supporting-data registry follows and verifies 218 final-paper diagnostic
  inputs, including earlier context-reversal forecasts, supervised component
  outputs, gain-intervention predictions, shuffled-target score files and donor
  maps. This closes the earlier release's gaps in supporting diagnostic outputs.
- All four `experiments/expN_*/summarize.py` entry points reproduce their selected
  CSV/JSONL rows from an isolated data directory. Download metadata under
  `.cache/huggingface` is excluded from research-file membership checks; other
  unexpected files and modified scientific files remain errors.
- Registered transfer score/ledger inputs and final updating inputs are selected
  by their frozen checksum mappings. Context-reversal response files are selected
  by the independent audit's exact checksum map, rather than mutable directory
  contents. Llama's five-seed score roster lacks a frozen checksum map; its
  files receive export-time checksums, and this distinction is preserved.
- Release tests cover tampering, missing/extra files, forbidden artifacts,
  traversal, symlinks, changed inputs, overwrite refusal, credential scanning,
  pooled human-review exports and independent component verification.
- Required formatting, Python correctness lint and shell syntax checks pass.

## Full workspace review

The initial review reported **798 passed, 16 failed, 1 skipped**. After the
manuscript and public-entry-point fixes, `make review` reports **822 passed, 2 failed, 1 skipped** across the maintained
test suites. It exits nonzero. The test runner now includes previously omitted
suites and collects every suite's outcome instead of stopping at the first
failure. The one skip recognizes a completed historical cohort; the synthetic
missing-model gate remains tested.

The unresolved failures are:

| Suite | Count | Reason |
| --- | --- | --- |
| Structural-OOD mechanism tests | 2 | A registered original adapter weight file is absent; a separate Qwen3-14B local model reference does not match the pinned commit. |

The two model-dependent tests are
`test_launcher_resolves_registered_pilot_without_submitting` and
`test_dry_run_freezes_exact_large_model_rosters_and_resources`. Their model
identity protections were retained. Missing weights were not replaced with
different checkpoints.

All **57 manuscript tests pass**. The obsolete checks required removed prose,
inlining comments, unused table files or old three-seed claims. Their replacements
check the active LaTeX inputs, current tables and eight-seed numerical authority.
Frozen numerical assertions for the original study are retained as checks on
that original analysis; they no longer require those results to be the current
main-text headline. PDF heading matching handles small-cap typography. The page
limit remains nine pages, and the complete discussion fits on page nine.

The mechanistic-summary check now validates 24 pinned lightweight artifacts
without requiring excluded activation tensors. The generator's full-audit API
still requires feature hashes; its summary-rendering CLI has an explicit
`--verify-hidden-states` option. Negative tests check summary tampering and the
strict full-audit path. LaTeX builds and archive checks now run in a temporary
copy, so reviewing the paper does not rewrite tracked PDFs, bibliography files
or archive manifests. Recorder paths are normalized before archiving.

Five scale-figure tests that initially failed because of the October directory
relocation also pass after mapping historical paths to the current root while
retaining checksum checks.

The repository-boundary tests pass after changing the remaining publication
entry point to the canonical manuscript directory. Synthetic budget tests use
their historical pricing date; production pricing-expiry checks were not changed.
The robustness test resolves its stored historical path, and the fresh-paper
test checks the generated files rather than an obsolete file count.

## Paper discrepancies

1. Tables 1/22 and Appendix E.6 say 318 updating questions. The actual accepted
   cohort contains 316, after two input exclusions. All reported point estimates
   reproduce on 316; the separate scale-accuracy holdout remains 318.
2. Table 22 prints −1.96 pp for Qwen3-14B's supporting-evidence lower CI. The
   frozen analysis and independent recomputation both give −1.92 pp.
3. Local manuscript sources predate the final supplied PDF. `make paper` does
   not reproduce that final PDF.
4. The final PDF's updating section needs to disclose separate 50-round,
   five-seed runs, rather than implying the same 300-round, three-seed checkpoints
   as the accuracy experiment. It also needs the five-draw scoring, stability
   tolerance, 221-family conditional bootstrap and AI-only material review.

These issues are recorded in package metadata. The exact final-source edits and
generated table bodies are prepared, but cannot be applied to the final PDF
without its actual LaTeX source. The older local source does not contain the
final updating section. Frozen data and numerical authorities were not rewritten.

## Environment and scope

Verification used Python 3.10.20, NumPy 1.26.4, pytest 8.4.2, Black 25.11.0,
Flake8 7.3.0, Flask 3.1.2, Matplotlib 3.10.8, datasets 2.16.1, PyArrow 11.0.0,
and scikit-learn 1.7.2. Missing review packages were installed in a temporary
environment; research runtimes were preserved. The CPU updating requirement is
separate from the original training stack.

Authored code is licensed MIT; authored data are licensed CC BY 4.0. See
`THIRD_PARTY.md` for scope. Individual human-review records, raw upstream
scrapes, model/optimizer weights, activations, caches, logs, failed pilots and
archives are excluded. Standard TeX `natbib` is supplied by the user's TeX
installation rather than redistributing the incomplete bundled copy.

Full model training and activation reconstruction were not rerun. Some legacy
launchers retain machine-specific paths. The portable release verifier and final
updating reproduction are the validated interfaces for the exported subset.
