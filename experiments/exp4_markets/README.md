# Experiment 4: Historical forecasting and fixed-history updating

Run from the code repository root after [downloading the data](../README.md):

```bash
python experiments/exp4_markets/summarize.py --data-root data --out results/exp4
```

The command saves `paper_results.csv`, `paper_results.jsonl`, `RESULTS.md` and
`provenance.json` under **`results/exp4/`**. It reads saved scientific
results and makes no model calls. The output directory must be new.

| Location | What is saved there |
| --- | --- |
| [Implementation](../../exp3_training_transfer/polymarket/) | Original data generation, evaluation and analysis code |
| `data/exp3_training_transfer/polymarket/data/` | Downloaded experiment inputs or frozen aggregates |
| `data/exp3_training_transfer/polymarket/reports/` | Downloaded result authorities and supporting outputs |
| `results/exp4/` | Locally generated readable and machine-readable result tables |

On Hugging Face, these paths start at the dataset root: omit the local `data/`
prefix. [Browse the dataset files](https://huggingface.co/datasets/od2961/inductive-forecasting-data/tree/main)
or open [the results index](https://huggingface.co/datasets/od2961/inductive-forecasting-data/blob/main/RESULTS.md).

Each result row records its source file, source SHA-256, condition, metric and
confidence level. Original 95% intervals remain labeled 95%; they are not silently
substituted for the paper's 90% intervals.

The accuracy experiment uses three seeds and 300 rounds. The separate updating diagnostic uses five seeds and 50 rounds, with 316 eligible questions rather than the 318-question accuracy-scale holdout. To independently check every updating contrast and its 100,000-draw interval:

```bash
python release/reproduce_updating.py --data-root data --intervals
```

Updating plans and saved forecasts are under `data/exp3_training_transfer/polymarket/qwen3_*_matched50_*` and its seed extensions. Its numerical authority is `data/paper/wcug_five_seed_updating_20261112.json`.
