# Qwen2.5-72B experiment

**Superseded:** the user selected Qwen3-32B. All ten jobs below were cancelled;
only model preparation had started. See `superseded.json` and the replacement
[`../qwen3_32b_extension_20261107/README.md`](../qwen3_32b_extension_20261107/README.md).

Submitted November 7, 2026. See [PROTOCOL.md](PROTOCOL.md) for the frozen design.
The model is `Qwen/Qwen2.5-72B-Instruct`, revision
`495f39366efef23836d0cfae4fbe635880d2be31`.

| Stage | Slurm job |
|---|---:|
| Download and verify base | 32142186 |
| Two-round infrastructure canary | 32142187 |
| Full training, seed 42 | 32142188 |
| Full training, seed 43 | 32142189 |
| Full training, seed 44 | 32142190 |
| Base updating + historical evaluations | 32142191 |
| Seed 42 updating + historical evaluations | 32142192 |
| Seed 43 updating + historical evaluations | 32142193 |
| Seed 44 updating + historical evaluations | 32142194 |
| Final analysis of all systems | 32142195 |

At submission verification, preparation was pending on scheduler priority and
all downstream jobs were pending on their intended dependencies. Training has
not yet passed its canary. Read Slurm and `logs/` for live status.

`submission.json` and `submission_receipts.jsonl` preserve the exact commands.
`registration.json` and `manifest.json` freeze the model, all three seeds,
materials, data, and source hashes. Do not edit registered sources in place;
record a separate infrastructure amendment and explicit recovery if needed.

Training needs eight A100 GPUs on node302. Evaluation needs eight A5000 GPUs on
node105. No existing job was interrupted. The full study retains the base and all
three trained seeds: 31,600 news-updating draws plus 10,456 historical forecasts.
Final output is `results/analysis.json`; it requires all four systems and includes
the historical Brier comparisons separately from hypothetical-news metrics.

Validation before submission: 33 CPU tests passed, all Python files compiled,
all Slurm scripts passed shell syntax checks, the complete dependency graph was
rendered without submission, and the pinned official snapshot's 37 weight files
were checked for available upstream size/checksum metadata (145,412,519,312 bytes).
Actual weight integrity, prompt token lengths, and GPU execution are validated
by preparation, per-run preflight, and the canary before full training proceeds.

This is an exploratory comparison: both model size and generation change from
Qwen3-8B. Original experiment results remain separate.
