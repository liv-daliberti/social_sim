# Can language models forecast inductively?

Code release candidate for the ICLR 2027 paper by Liv G. d’Aliberti, Lillio Mok,
Kate Sieck and Manoel Horta Ribeiro.

Start with [the release guide](release/README.md). It maps each result to its
frozen artifacts, explains the data layout, and records publication issues.
Authored code uses the [MIT license](LICENSE); authored data use CC BY 4.0.
[Third-party material](THIRD_PARTY.md) retains its original terms. The supplied final PDF
is newer than the included local manuscript sources.

| Directory | Purpose |
| --- | --- |
| `exp1_prospective/` | Prospective forecasts and controlled evidence updates |
| `exp2_v2/biased_news/` | Coin City contextual inference and mechanistic probes |
| `exp3_training_transfer/` | Synthetic transfer, historical-market training and evidence updating |
| `paper/` | Analysis/figure generators and older local manuscript sources |
| `release/` | Release selection, checksums and portable updating reproduction |

Data are prepared separately for Hugging Face. Their paths mirror this tree;
download them into a separate data directory for the portable check below.
The repository does not contain model weights, raw market scrapes or individual
human-review responses.

```bash
python -m venv .venv
.venv/bin/pip install -r release/requirements-analysis.txt
OPENBLAS_NUM_THREADS=1 .venv/bin/python release/reproduce_updating.py \
  --data-root /path/to/data --intervals
```

This reproduces final Tables 1/22 from saved predictions, including their paired
family bootstrap intervals, with no model calls. It checks source hashes,
prompt identities, training receipts and coverage before comparing estimates.
The analysis uses 316 eligible questions, five fitted seeds per model and five
draws per condition. See the release guide for the final PDF's denominator and
confidence-bound discrepancies.

The original experiment entry points may require the data overlaid on this
tree, machine-specific model paths, and the original training stack. The
lightweight analysis requirement is not a complete model-training environment.
Workspace-wide tests also reference withheld/historical artifacts; use the
portable release checks for this public subset.

Please use the metadata in [CITATION.cff](CITATION.cff) when citing this work.
