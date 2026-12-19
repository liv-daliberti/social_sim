# Experiment 2: Contextual relationship inference

Run from the code repository root after [downloading the data](../README.md):

```bash
python experiments/exp2_context/summarize.py --data-root data --out results/exp2
```

The command saves `paper_results.csv`, `paper_results.jsonl`, `RESULTS.md` and
`provenance.json` under **`results/exp2/`**. It reads saved scientific
results and makes no model calls. The output directory must be new.

| Location | What is saved there |
| --- | --- |
| [Implementation](../../exp2_v2/biased_news/) | Original data generation, evaluation and analysis code |
| `data/exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/design/` | Downloaded experiment inputs or frozen aggregates |
| `data/exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/analysis/` | Downloaded result authorities and supporting outputs |
| `results/exp2/` | Locally generated readable and machine-readable result tables |

On Hugging Face, these paths start at the dataset root: omit the local `data/`
prefix. [Browse the dataset files](https://huggingface.co/datasets/od2961/inductive-forecasting-data/tree/main)
or open [the results index](https://huggingface.co/datasets/od2961/inductive-forecasting-data/blob/main/RESULTS.md).

Each result row records its source file, source SHA-256, condition, metric and
confidence level. Original 95% intervals remain labeled 95%; they are not silently
substituted for the paper's 90% intervals.
