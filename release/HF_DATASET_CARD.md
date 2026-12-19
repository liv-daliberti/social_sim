---
license: cc-by-4.0
language:
- en
pretty_name: Can language models forecast inductively?
task_categories:
- text-generation
configs:
- config_name: evidence_updating
  default: true
  data_files:
  - split: test
    path: release/derived/updating_per_question.jsonl
- config_name: historical_train
  data_files:
  - split: train
    path: exp3_training_transfer/polymarket/data/exp3b_registered/train.tasks.jsonl
- config_name: historical_development
  data_files:
  - split: validation
    path: exp3_training_transfer/polymarket/data/exp3b_registered/dev.tasks.jsonl
- config_name: historical_test
  data_files:
  - split: test
    path: exp3_training_transfer/polymarket/data/exp3b_registered/test.tasks.jsonl
- config_name: scale_holdout
  data_files:
  - split: test
    path: exp3_training_transfer/polymarket/data/exp4_scale_registered/test.tasks.jsonl
---

# Can language models forecast inductively?

Local data-release candidate accompanying the ICLR 2027 paper by Liv G.
d’Aliberti, Lillio Mok, Kate Sieck and Manoel Horta Ribeiro. Code is prepared for
the authors' [GitHub repository](https://github.com/liv-daliberti/social_sim).
Authored data are licensed under **CC BY 4.0** (see `LICENSE`). This applies
to the authors' contributions; underlying third-party content retains its
original terms. Publication is pending resolution of the paper discrepancies
recorded below.

## Contents and use

The default `evidence_updating` configuration contains **5,688 rows**: 316
questions × three model sizes × six systems (base and seeds 42–46). Each row
contains the five-draw mean probability under no news, supporting, opposing and
irrelevant evidence; three directional/stability success indicators; and the
model, seed, training round, question and event identifiers. `training_seed=0`
denotes an untrained base, not an additional fitted seed. All trained systems in
this configuration use 50 training rounds.

Probabilities are on [0, 1]. Supporting success requires a strict increase,
opposing success a strict decrease, and irrelevant stability an absolute change
at most 1e-12 relative to the no-news forecast. Repeated forecasts and rows from
the same market are dependent. This preview is a derived convenience table;
`release/derived/provenance.json` identifies its frozen response inputs and hash.

The four historical-market configurations expose the original frozen task
JSONL files separately. The training split has 1,736 markets; the original
test has 1,024; the separate scale holdout has 318. Do not conflate that
318-market holdout with the **316** eligible fixed-history updating questions.
The task files include outcomes for scoring and must not be shown to models or
material generators in a way that leaks their answer fields.

The other experiment directories preserve selected original layouts, including
Coin City tasks, generated evidence, production responses, Arrow training
datasets, registered endpoint scores, and frozen aggregate analyses. The
companion code release's `release/README.md` maps results to these paths.
Extract the data over a separate copy of the code tree when a legacy analysis
expects repository-relative inputs. Some older launchers retain historical
absolute paths and require local environment setup.

## Provenance and verification

Every distributed file is enumerated in the bundle-level
`release_manifest.json`, with its size and SHA-256. The companion code's
`release/manage.py verify` checks both component trees. Retain that manifest
when separating code and data for upload. The public `release_component.json`
inside this dataset also records the data tree's membership and checksums.
Research artifacts are copied byte-for-byte, including historical provenance
paths. Export verification does not attest that full model training has been
repeated.

The companion `release/reproduce_updating.py --intervals` verifies all saved
updating source hashes and recomputes Table 1/22 changes and 100,000 paired
connected-market-family bootstrap intervals. Intervals are conditional on the
five saved training seeds and forecasts; they do not include new-seed variance
or multiplicity adjustment. The 316 questions form 221 connected families.

## Evidence and review limitations

Evidence packets describe hypothetical interventions, not verified reports of
real events. Fixed-history updating materials have AI-only review; no independent
human-validation claim applies to them. An earlier Experiment 1 materials check
has a separate pooled human-review summary in the code release. Individual
human-review ratings, identifiers, timestamps and databases are withheld.

The final PDF reports 318 questions for Tables 1/22, while the saved updating
analysis uses 316 after two input exclusions. Table 22 prints a Qwen3-14B
supporting-evidence lower bound of −1.96 pp; saved data reproduce −1.92 pp.
The code release records these discrepancies rather than modifying results.

Upstream raw market scrapes, rolling collection snapshots, checkpoints,
optimizer states, activation tensors, caches, logs and failed pilots are
excluded. This subset supports frozen-result checking; it does not reconstruct
every historical request, human rating or exploratory diagnostic run.

## Citation

Liv G. d’Aliberti, Lillio Mok, Kate Sieck, and Manoel Horta Ribeiro.
*Can language models forecast inductively?* ICLR 2027. See `CITATION.cff` in the
companion code release.
