# Release audit — December 19, 2026

The target is the supplied final `forecasting-49.pdf`, identified by SHA-256 in
`policy.json`. The package is a local candidate for GitHub code and Hugging Face
data. No remote repository has been changed.

## Verified

- Final updating changes and all nine confidence intervals reproduce from saved
  forecasts: 316 eligible questions, 221 connected families, seeds 42–46,
  five forecasts per condition, and 100,000 paired family bootstrap resamples.
  The actual output is saved in `updating_reproduction.json`.
- All five Hugging Face configurations load with networking disabled: updating
  preview 5,688 rows; historical train 1,736; development 512; original test
  1,024; separate scale holdout 318. Each configuration uses its own schema.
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

`make review` reports **798 passed, 16 failed, 1 skipped** across the maintained
test suites. It exits nonzero. The test runner now includes previously omitted
suites and collects every suite's outcome instead of stopping at the first
failure. The one skip recognizes a completed historical cohort; the synthetic
missing-model gate remains tested.

The unresolved failures are:

| Suite | Count | Reason |
| --- | --- | --- |
| Structural-OOD mechanism tests | 2 | A registered original adapter weight file is absent; a separate Qwen3-14B local model reference does not match the pinned commit. |
| Manuscript tests | 14 | Local manuscript/table assertions, compiled-input archive checks, page-limit checks and workshop wording do not all agree with the current local sources/build artifacts. Final LaTeX sources are not available in the supplied attachment. |

The two model-dependent tests are
`test_launcher_resolves_registered_pilot_without_submitting` and
`test_dry_run_freezes_exact_large_model_rosters_and_resources`. Their model
identity protections were retained. Missing weights were not replaced with
different checkpoints.

The manuscript failures span `test_layout.py`,
`test_mechanistic_probe_extension.py`, `test_result_claims.py`, and
`test_socialagent_workshop.py` under `paper/tests/`. They remain failures;
assertions were not removed to make the review pass. Five scale-figure tests
that initially failed because of the October directory relocation pass after
mapping historical paths to the current root while retaining checksum checks.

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

These issues are recorded in package metadata. Frozen data and published
numerical authorities were not rewritten.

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
