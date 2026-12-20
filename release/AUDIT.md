# Release audit — December 19, 2026

The code/data release candidate is public at
https://github.com/liv-daliberti/social_sim and
https://huggingface.co/datasets/od2961/inductive-forecasting-data.
This follow-up prepares the user's independent-reader check; no versioned release
or tag is created. The user will apply the final manuscript changes in Overleaf.

## Final-paper object audit

[FINAL_ARTIFACT_AUDIT.md](../paper/FINAL_ARTIFACT_AUDIT.md) and its JSON companion
map **all 23 tables and nine figures** in the supplied `forecasting-49.pdf`, whose
SHA-256 is pinned in the artifact map. The audit compares **98 numeric rows**
against the available LaTeX cells: **96 match**, one has the known Table 22 CI
correction, and one has the newly confirmed Table 21 rounding correction. There
are no other unexpected row mismatches. This is a printed-cell comparison, not
an independent derivation of every final confidence bound.

Additional independent checks recompute the descriptive coin-probe table,
relational-depth results, and all six price-ablation condition/model summaries
from saved per-question forecasts. Price-ablation scoring preserves the original
10⁻⁶ probability clamp and invalid-forecast loss. Qwen3-32B's with-price mean is
0.11504794376627724, so Table 21 and nearby prose need **.1150**, not .1151.
The older checked-in appendix has been corrected; the final PDF has not.

The full audit identifies source and rendering limits explicitly:

- The final source is newer than the local manuscript. The user has taken on
  Overleaf edits; [OVERLEAF_CHECKLIST.md](../paper/OVERLEAF_CHECKLIST.md) gives
  page-by-page replacements, including all known numerical/methods corrections.
- Several final captions specify 90% intervals, while legacy generators read
  original 95% bounds. Printed LaTeX agreement alone does not establish the
  final 90% generation procedure. The viewer labels each saved interval level.
- Embedded drawing commands for Figure 4 match the local asset. Compared local
  assets for Figures 3, 5, 6, 8 and 9 differ from the final PDF. A drawing-stream
  mismatch alone does not establish a numerical error. Final source/assets and
  final 90% interval procedures remain needed before exact-paper certification.

The audit CLI writes a new output directory and never edits the supplied PDF.
`--require-ready` fails while the documented final-paper items remain open.

## Numerical and release verification

- All nine final updating changes and 95% intervals independently reproduce:
  316 questions, 221 connected families, seeds 42–46, five forecasts per
  condition, and 100,000 paired family-bootstrap resamples.
- All eight current Qwen3-4B/8B transfer cells reproduce from hash-verified
  endpoint scores, including original 95% and final-paper 90% intervals.
- The default Hugging Face results configuration contains **2,968 source-linked
  rows across 19 analyses and 47 frozen numerical authorities**. Added coverage
  includes relational depth, reference selection, generator-population robustness
  and the price-history ablation. CSV/JSONL values and every source pointer/hash
  are checked. The four offline experiment entry points regenerate their rows
  from an explicit separate data directory without model calls.
- The additional updating configuration contains 5,688 rows. Historical task
  configurations contain 1,736 training, 512 development, 1,024 original-test and
  318 scale-holdout rows. Each uses its own schema.
- The supporting registry verifies **224 provenance-linked diagnostic inputs**,
  including the relational-depth diagnostic's raw responses. Scientific artifacts
  retain their original bytes. Model weights, activation tensors, private human
  records and bulk upstream scrapes remain outside the release.
- Exporter tests cover tampering, missing/extra files, credential patterns,
  traversal, symlinks, overwrite refusal and separate component verification.
  Hugging Face download-cache metadata is the only ignored data-cache subtree.

## Test scopes and unresolved model prerequisites

`make review-release` runs lint, correctness checks, shell syntax checks and all
maintained model-free research-workspace tests: **833 passed, zero failed,
one skipped, two explicitly deselected**. The skip recognizes a completed
historical cohort. All **61 manuscript tests pass**, including new checks that
reject changed printed values, unexpected signs and an unregistered PDF.
These broad workspace suites require their research inputs at their original
paths. The public download interface is the four offline summary commands and
`SOCIAL_SIM_DATA_ROOT=data python -m pytest -q release/tests`.

`make model-check` still executes the two original live-artifact integrations.
They fail in this environment:

| Check | Remaining prerequisite |
| --- | --- |
| `test_launcher_resolves_registered_pilot_without_submitting` | Original Qwen3-8B pilot adapter weights are absent. |
| `test_registered_large_model_cli_preflight` | The Qwen3-14B local `main` reference differs from the registered pinned commit. |

The old resource-roster test is now a portable unit test with explicitly
synthetic filesystem fixtures. Original CLI preflight is retained as a marked
live integration check. Added negative tests reject missing weights, wrong
adapter bases, ambiguous report directories and incorrect pinned references.
No production launcher identity gate was removed or loosened. No synthetic
fixture is used for inference or presented as a recovered original checkpoint.

`make review` continues to include the two live integrations and therefore
remains nonzero here. A passing model-free review does not certify recovery of
the original models or a rerun of training.

## Remaining manuscript edits and scope

The supplied final PDF still needs the 316-question updating denominator, the
Table 22 −1.92 pp bound, Table 21 .1150 rounding, separate 50-round/five-seed
training disclosure, exact scoring/bootstrap scope, and AI-only material-review
disclosure. The shared training schedule needs the updating exception. The
Overleaf checklist separates these definite changes from the remaining
figure/interval provenance work.

Full training and activation reconstruction were not rerun. Legacy launchers
retain machine-specific paths. MIT applies to authored code; CC BY 4.0 applies
to authored data contributions, subject to the retained third-party terms.
