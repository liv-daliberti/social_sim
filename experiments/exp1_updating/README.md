# Experiment 1: Evidence-selective updating

Run from the code repository root after [downloading the data](../README.md):

```bash
python experiments/exp1_updating/summarize.py --data-root data --out results/exp1
```

The command saves `paper_results.csv`, `paper_results.jsonl`, `RESULTS.md` and
`provenance.json` under **`results/exp1/`**. It reads saved scientific
results and makes no model calls. The output directory must be new.

| Location | What is saved there |
| --- | --- |
| [Implementation](../../exp1_prospective/) | Original data generation, evaluation and analysis code |
| `data/exp1_prospective/data/results/` | Downloaded experiment inputs or frozen aggregates |
| `data/exp1_prospective/context_reversal/results/` | Downloaded result authorities and supporting outputs |
| `results/exp1/` | Locally generated readable and machine-readable result tables |

On Hugging Face, these paths start at the dataset root: omit the local `data/`
prefix. [Browse the dataset files](https://huggingface.co/datasets/od2961/inductive-forecasting-data/tree/main)
or open [the results index](https://huggingface.co/datasets/od2961/inductive-forecasting-data/blob/main/RESULTS.md).

Each result row records its source file, source SHA-256, condition, metric and
confidence level. Original 95% intervals remain labeled 95%; they are not silently
substituted for the paper's 90% intervals.
