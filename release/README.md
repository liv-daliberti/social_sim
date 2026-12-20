# Final-paper code and data release

This prepares a **local release candidate** for *Can language models forecast
inductively?* (ICLR 2027), using the supplied `forecasting-49.pdf` as the paper
reference. Its SHA-256 is recorded in `policy.json`. Nothing is uploaded by these
tools. Authored code is MIT-licensed and authored data are licensed CC BY 4.0;
third-party material retains its original terms. See `THIRD_PARTY.md`.

The research workspace contains uncommitted changes and older experiments.
`manage.py` reads the current files, including selected uncommitted source, and
exports them without editing the research inputs. The source Git revision alone
does not identify this candidate: the generated manifest identifies every file
by its actual bytes. Detailed verification results and remaining failures are
recorded in [AUDIT.md](AUDIT.md).

Public users should start with [`experiments/`](../experiments/README.md), whose
four entry points match the paper. The Hugging Face dataset now has a default
`paper_results` viewer, readable `RESULTS.md`, CSV export, supporting-data registry,
and the correction guide. The main README documents every saved location.

## Prepare and inspect

Run from the repository root with Python 3.10 or later and the CPU requirements
installed (`python -m pip install -r release/requirements-analysis.txt`):

```bash
python release/prepare_hf.py
python release/collect_supporting_data.py
python release/prepare_results.py --out release/derived/results-browser
python release/manage.py plan --out build/release-plan.json
python release/manage.py build --plan build/release-plan.json --out build/release-candidate
python release/manage.py verify build/release-candidate
```

The plan lists each selected relative path, component, byte count, group and
SHA-256. Review `release/policy.json` and the plan before publication. Empty data
patterns, missing required files, changed registered scores, malformed JSON/JSONL,
symlinks, and recognized credential patterns stop the export. Credential scanning
is a useful check, not a guarantee of absence of every kind of sensitive content.

Outputs are created exclusively. Choose a new output path for a subsequent plan
or candidate. A changed input invalidates the plan. Interrupted exports remove
their temporary directory and leave the destination absent. Original artifacts
are never normalized or rewritten; absolute paths in historical provenance are
retained so their recorded hashes remain meaningful.

The bundle has two trees and one manifest:

| Path | Contents |
| --- | --- |
| `code/` | Maintained source, tests, protocols, paper generators and local manuscript sources |
| `data/` | Selected frozen tasks, responses, aggregate results, registered score files and receipts, preserving repository-relative paths |
| `release_manifest.json` | Complete member list, checksums, source revision, dirty-worktree flag, exclusions and publication blockers |

`code/` has the GitHub README and citation metadata. `data/` has a Hugging Face
dataset card, explicit viewer configurations, LFS attributes, and a 5,688-row
updating preview. Each tree contains `release_component.json` so it can be
verified after the two repositories are distributed separately:

```bash
python release/manage.py verify-component /path/to/code
python release/manage.py verify-component /path/to/data
```

`prepare_hf.py` needs the CPU analysis requirement described below and runs once
before planning. Its derived JSONL and provenance are ignored by the code Git
repository and selected explicitly for the data component. The card's file
configuration follows [Hugging Face's dataset configuration documentation](https://huggingface.co/docs/hub/datasets-manual-configuration).

From a copied bundle, integrity verification requires only Python's standard
library:

```bash
python /path/to/bundle/code/release/manage.py verify /path/to/bundle
```

For the older experiment entry points, copy `data/` over a separate copy of
`code/` to recreate the original relative layout. Some historical commands also
need local model paths or pinned training dependencies. Integrity verification
does not establish that every legacy launcher runs on an arbitrary machine.

## Reproduce the final updating table

This check reads saved model forecasts; it makes no model or network calls and
writes no research outputs:

```bash
python -m venv /tmp/forecasting-analysis
/tmp/forecasting-analysis/bin/pip install -r release/requirements-analysis.txt
OPENBLAS_NUM_THREADS=1 /tmp/forecasting-analysis/bin/python \
  release/reproduce_updating.py --intervals
```

To test the exported candidate independently of workspace data:

```bash
OPENBLAS_NUM_THREADS=1 /tmp/forecasting-analysis/bin/python \
  build/release-candidate/code/release/reproduce_updating.py \
  --data-root build/release-candidate/data --intervals
```

The check validates every source checksum enumerated by the saved analysis,
prompt identities, exact response coverage, five draws per forecast, seeds
42–46, 50-round completion receipts and all nine point estimates. `--intervals`
also recomputes 100,000 paired connected-family bootstrap resamples, keeping
question weighting and the original RNG seed. These intervals are conditional
on the five saved training seeds; seeds are not resampled.

## Paper-to-artifact map

| Paper result | Frozen authority / selected inputs |
| --- | --- |
| Exp. 1 prospective updates | `exp1_prospective/data/results/consistency_report_2026-06-17.json`, clustered uncertainty and robustness reports, frozen June 9 selection and June 10 evidence packets |
| Exp. 1 context reversal, App. B | `exp1_prospective/context_reversal/results/fresh_evaluation_v1/`, frozen materials, and ladder diagnostic inputs/results |
| Exp. 1 human materials check | `release/human_review_aggregate.json`; pooled descriptive counts only |
| Exp. 2 Coin City, symbols, probes and interventions | `exp2_v2/biased_news/data/` selected design/analysis/production-response files and probe reports; activation tensors excluded |
| Exp. 3 domain/structure transfer | `coin_city_structural/reports/registered_results.json`, eight-seed Qwen reports, five-seed Llama report, exact named score files, and Arrow training datasets |
| Exp. 3 structural OOD | `mechanism_family/reports/c3_mechanism_full_aggregate.json`, its exact score/ledger inputs and Arrow datasets |
| Exp. 3 exploratory diagnostics | Completed supervised, native-cell, gain-intervention and shuffled-target authorities and their provenance-linked inputs/outputs; see `SUPPORTING_DATA.json` |
| Exp. 4 historical markets and scale | `polymarket/data/exp3b_registered/`, `exp4_scale_registered/`, selected final reports and per-task predictions |
| Tables 1/22 fixed-history updating | `paper/wcug_five_seed_updating_20261112.json` and every file enumerated by its `sources` mapping, plus AI-reviewed evidence materials and exclusions |

Exp. 3/4 paths in this table are below `exp3_training_transfer/`. Arrow datasets
retain their original Hugging Face `datasets` layout; model training needs the
original experiment stack, which is separate from the CPU analysis requirement.

## Publication issues requiring resolution

The exact final-source replacements and generated Tables 1/22 are in
[paper/final_version_corrections.md](../paper/final_version_corrections.md).
The manuscript checks now follow active sources and frozen numerical results;
passing those checks does not mean the older local source reproduces the final PDF.

1. The final PDF says **318** questions for the updating study in Table 1 and
   Appendix E.6. The saved analysis and accepted data contain **316** questions,
   **221** connected families, after two input exclusions. Table 1's numerical
   values reproduce on 316 questions. The separate accuracy-scale holdout has
   318 questions; these are different analysis denominators.
2. Table 22 prints the Qwen3-14B supporting-evidence lower CI as **−1.96** pp.
   The saved five-seed analysis and independent recomputation give **−1.92** pp.
3. Appendix E.6 needs to state that the updating study uses separate 50-round
   runs with five seeds, whereas the accuracy study uses 300 rounds and three
   seeds. It also needs the five-draw averaging, exact-stability tolerance,
   221-family bootstrap, conditional interval scope and AI-only material review.
4. The local `paper/main.tex` and `appendix.tex` predate the supplied final PDF.
   Obtain the final LaTeX source before describing this as an exact final-paper
   source archive. Existing `make paper` builds the older local manuscript.
5. Full training and activation reconstruction are outside the checks performed
   here. Historical absolute paths and machine-specific launchers remain in the
   preserved experiment source. The portable release tools and updating check
   work separately from those launchers.

Individual human-review rows, reviewer IDs, timestamps, review databases, model
weights, optimizer states, hidden-state tensors, raw upstream market scrapes,
mutable collection snapshots and failed/pilot runs are excluded. The pooled
human-review file records the hash of its private aggregate source but does not
allow reconstruction of participant records. Raw human-review analyses cannot be
rerun from this public subset.

## Release-tool checks

```bash
python -m pip install -r release/requirements-checks.txt
python -m pytest -q release/tests
```

In a downloaded code checkout, set `SOCIAL_SIM_DATA_ROOT=/path/to/data` to run
the six results-data tests against the published dataset. Generic exporter and
integrity tests run without the scientific data; missing results-data tests are
explicitly marked skipped. `release/collect_supporting_data.py` validates the
additional final-paper diagnostic inputs before planning. Regenerate the public
result index with `release/prepare_results.py --out NEW_DIRECTORY`; its default
output is `release/derived/results`, and the current publication selection uses
`release/derived/results-browser`.

These checks exercise export integrity, traversal/symlink rejection, changed
inputs, interrupted staging, duplicate members, credential detection and the
pooled human-review boundary. The workspace's broader scientific test suites
remain available through `make review`; their results must be reported separately.

Authored software uses the [MIT license](../LICENSE). Authored data use
[CC BY 4.0](LICENSE_DATA_CC_BY_4_0.txt); upstream and bundled third-party material
retains its own terms. The CC text was retrieved from [Creative Commons
maintained license text](https://github.com/creativecommons/team-open/blob/main/LICENSE).

## Final-paper readiness and independent-reader handoff

The [Overleaf checklist](../paper/OVERLEAF_CHECKLIST.md) is the user's manuscript
edit list. The [full artifact audit](../paper/FINAL_ARTIFACT_AUDIT.md) covers all
23 tables and nine figures, with 98 numeric-row comparisons and explicit remaining
figure/90%-interval provenance gaps. Matching the local table cells is separate
from independently deriving all interval endpoints.

For the maintained research workspace, `make review-release` runs lint and every
model-free suite; the two live artifact checks are explicitly deselected.
`make model-check` retains their original fail-closed checks. `make review` still
includes them. These broad workspace suites require the research inputs at their
original paths; the public offline commands and release tests are the separate
downloaded-data interface.

To rerun the artifact audit against the supplied reference PDF:

```bash
python paper/audit_final_artifacts.py --pdf /path/to/forecasting-49.pdf --data-root data --out results/artifact-audit
```

Add `--compare-figures` after installing `paper/requirements-audit.txt` to compare
embedded drawing streams. Poppler's `pdftotext` is required. `--require-ready`
returns a failure while final-source/interval/figure items remain open. The audit
never overwrites its output directory.
