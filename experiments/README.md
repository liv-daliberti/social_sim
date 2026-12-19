# Experiments in paper order

These are the public entry points for *Can language models forecast inductively?*
Each folder matches one paper experiment. Commands read a separately downloaded
data release and save new result tables without model calls.

| Paper experiment | Entry point | Main result |
| --- | --- | --- |
| 1 — evidence-selective updating | [exp1_updating](exp1_updating/README.md) | Revision selectivity and fixed-news context reversal |
| 2 — contextual relationship inference | [exp2_context](exp2_context/README.md) | Coin City forecasts, arbitrary labels, probes and interventions |
| 3 — training and transfer | [exp3_transfer](exp3_transfer/README.md) | Domain/structure transfer, supervised and shuffled-target diagnostics |
| 4 — historical forecasting | [exp4_markets](exp4_markets/README.md) | Historical-market accuracy and the separate updating diagnostic |

## Download and summarize

Run from the code repository root:

```bash
python -m pip install -r experiments/requirements.txt
python experiments/download_data.py --out data
python experiments/exp1_updating/summarize.py --data-root data --out results/exp1 --verify-data
python experiments/exp2_context/summarize.py --data-root data --out results/exp2
python experiments/exp3_transfer/summarize.py --data-root data --out results/exp3
python experiments/exp4_markets/summarize.py --data-root data --out results/exp4
```

`--verify-data` checks the downloaded file list and hashes; once suffices for an
unchanged download. Use `download_data.py --revision COMMIT_SHA` to pin a dataset
version. Each output directory must be new and outside the data directory.

Every summary command writes:

| Output | Contents |
| --- | --- |
| `paper_results.csv` | Numerical results for spreadsheet use |
| `paper_results.jsonl` | Same rows, with analysis, condition, source path and source hash |
| `RESULTS.md` | Readable tables and source links |
| `provenance.json` | Input/output checksums and result counts |

The commands summarize frozen outputs. Experiment 3 additionally recomputes its
eight-seed transfer intervals from saved score files. Exact updating reproduction
is documented under Experiment 4. Training and model inference use the original
implementations linked in each experiment's README and require their original
dependencies, model files and compute.

## Implementation and provenance

The implementation paths recorded in the frozen manifests remain stable:

- `exp1_prospective/` implements Experiment 1.
- `exp2_v2/biased_news/` implements Experiment 2; `exp2_simulated_worlds/`
  contains the introductory coin-flip probe and older support code.
- `exp3_training_transfer/coin_city_structural/`, `mechanism_family/` and
  `overnight_diagnostics_20260921/` implement Experiment 3.
- `exp3_training_transfer/polymarket/` implements Experiment 4.

Use this directory for navigation in paper order. `release/` manages public
packaging, and `paper/` contains manuscript generators, numerical checks and
the final-paper correction guide.
