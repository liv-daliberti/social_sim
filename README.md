# Can language models forecast inductively?

Code and data for the ICLR 2027 paper by Liv G. d’Aliberti, Lillio Mok, Kate Sieck
and Manoel Horta Ribeiro.

**[Browse the results and data on Hugging Face](https://huggingface.co/datasets/od2961/inductive-forecasting-data)** ·
**[Readable results tables](https://huggingface.co/datasets/od2961/inductive-forecasting-data/blob/main/RESULTS.md)** ·
**[Paper corrections](paper/final_version_corrections.md)**

## Code in paper order

Start in [`experiments/`](experiments/README.md). These four entry points match
the paper and read the separately downloaded data release.

| Paper experiment | Entry point | Implementation |
| --- | --- | --- |
| 1. Evidence-selective updating | [exp1_updating](experiments/exp1_updating/README.md) | `exp1_prospective/` |
| 2. Contextual relationship inference | [exp2_context](experiments/exp2_context/README.md) | `exp2_v2/biased_news/` |
| 3. Training and transfer | [exp3_transfer](experiments/exp3_transfer/README.md) | `exp3_training_transfer/coin_city_structural/`, `mechanism_family/`, `overnight_diagnostics_20260921/` |
| 4. Historical forecasting and updating | [exp4_markets](experiments/exp4_markets/README.md) | `exp3_training_transfer/polymarket/` |

The original implementation paths remain stable because frozen manifests record
them. `paper/` holds manuscript generators and numerical checks; `release/`
holds packaging and data-validation tools. The introductory coin-flip probe is
under `exp2_simulated_worlds/biased_news/`.

## Download data and save results locally

```bash
python -m pip install -r experiments/requirements.txt
python experiments/download_data.py --out data
python experiments/exp1_updating/summarize.py --data-root data --out results/exp1 --verify-data
python experiments/exp2_context/summarize.py --data-root data --out results/exp2
python experiments/exp3_transfer/summarize.py --data-root data --out results/exp3
python experiments/exp4_markets/summarize.py --data-root data --out results/exp4
```

`data/` contains the downloaded frozen inputs. Each `results/expN/` contains new
`paper_results.csv`, `paper_results.jsonl`, `RESULTS.md` and `provenance.json`.
The commands make no model calls. Output directories must be new and outside
`data/`. Use `download_data.py --revision COMMIT_SHA` for a pinned dataset version.

## What is saved on Hugging Face?

These paths are relative to the [dataset root](https://huggingface.co/datasets/od2961/inductive-forecasting-data/tree/main).
After downloading, they appear beneath your local `data/` directory.

| Hugging Face path | Contents |
| --- | --- |
| `RESULTS.md` | Readable tables and links to frozen numerical authorities |
| `results/paper_results.jsonl` and `.csv` | Filterable results across all four experiments, with source paths, hashes and confidence levels |
| `results/provenance.json` | Sources and checksums for the browsable results |
| `exp1_prospective/data/` | Frozen market selection, evidence packets and updating analyses |
| `exp1_prospective/context_reversal/` | Earlier and finite-rule reversal designs, saved forecasts and analyses |
| `exp2_v2/biased_news/data/` | Coin City tasks, keys, responses, probe summaries and causal-intervention outputs |
| `exp3_training_transfer/coin_city_structural/` and `mechanism_family/` | Transfer training/evaluation datasets, registered score files and aggregate results |
| `exp3_training_transfer/overnight_diagnostics_20260921/` | Supervised, gain-intervention and shuffled-target diagnostic inputs and saved outputs |
| `exp3_training_transfer/polymarket/data/` | Frozen historical-market train/dev/test tasks and the separate 318-market holdout |
| `exp3_training_transfer/polymarket/reports/` | Historical accuracy summaries and saved per-task forecasts |
| `exp3_training_transfer/polymarket/qwen3_*_matched50_*` | Separate fixed-history updating plans, forecasts and training receipts |
| `release/derived/updating_per_question.jsonl` | 5,688 per-question updating rows, suitable for the dataset viewer |
| `SUPPORTING_DATA.json` | Exact provenance-linked supporting diagnostic inputs |
| `human_review_aggregate.json` | Pooled descriptive human-materials check |
| `release_component.json` | Complete distributed file list, byte sizes and SHA-256 checksums |
| `PAPER_CORRECTIONS.md` and `results/tables/` | Exact final-paper corrections and generated corrected Tables 1/22 |

Individual human-review records, bulk upstream scrapes, model/optimizer weights,
activation tensors, caches and failed pilots are excluded. The public data
support inspection of reported results; they do not include every original
training environment or model checkpoint.

## Verify the numerical results

```bash
python release/manage.py verify-component data
OPENBLAS_NUM_THREADS=1 python release/reproduce_updating.py --data-root data --intervals
```

The second command checks the saved updating forecasts and all nine changes and
100,000-draw confidence intervals. Experiment 3’s summary command recomputes the
eight current transfer cells and their 90% intervals from saved scores.

The manuscript suite passes 57 tests. Two model-dependent integration checks
still require missing original weights or the exact pinned model reference.
See [the audit](release/AUDIT.md) for the tested scope. The local LaTeX source
predates the supplied final PDF, so passing local manuscript tests does not
establish an exact rebuild of that final version.

The updating study uses **316 eligible questions, five seeds and 50 rounds**;
the accuracy-scale holdout uses **318 questions, three seeds and 300 rounds**.
The [correction guide](paper/final_version_corrections.md) documents the final
PDF’s denominator, CI-bound and methods changes. These edits still need to be
applied to its final LaTeX source.

Authored code uses [MIT](LICENSE); authored data use CC BY 4.0. Third-party
material retains its [original terms](THIRD_PARTY.md). Please cite the paper
using [CITATION.cff](CITATION.cff).
