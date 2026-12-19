# Experiment 3: Training and transfer

Run from the code repository root after [downloading the data](../README.md):

```bash
python experiments/exp3_transfer/summarize.py --data-root data --out results/exp3
```

The command saves `paper_results.csv`, `paper_results.jsonl`, `RESULTS.md` and
`provenance.json` under **`results/exp3/`**. It reads saved scientific
results and makes no model calls. The output directory must be new.

| Location | What is saved there |
| --- | --- |
| [Implementation](../../exp3_training_transfer/coin_city_structural/) | Original data generation, evaluation and analysis code |
| `data/exp3_training_transfer/coin_city_structural/reports/` | Downloaded experiment inputs or frozen aggregates |
| `data/exp3_training_transfer/overnight_diagnostics_20260921/` | Downloaded result authorities and supporting outputs |
| `results/exp3/` | Locally generated readable and machine-readable result tables |

On Hugging Face, these paths start at the dataset root: omit the local `data/`
prefix. [Browse the dataset files](https://huggingface.co/datasets/od2961/inductive-forecasting-data/tree/main)
or open [the results index](https://huggingface.co/datasets/od2961/inductive-forecasting-data/blob/main/RESULTS.md).

Each result row records its source file, source SHA-256, condition, metric and
confidence level. Original 95% intervals remain labeled 95%; they are not silently
substituted for the paper's 90% intervals.

The summary command recomputes all eight Qwen3-4B/8B transfer cells and their 90% intervals from hash-verified scores. It also exports the SFT, gain-intervention and shuffled-target diagnostics. Shared mechanism-family implementations are under `exp3_training_transfer/mechanism_family/`.
