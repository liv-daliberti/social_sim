# November 6 Exp. 4 reproduction

This campaign restores the three requested model families after recovery checks
failed to locate their original nine final adapters. See [PROTOCOL.md](PROTOCOL.md).
All frozen paper results remain unchanged. New results are an A100 replication.

## Submitted runs on node302

| Model | Canary | Full seeds 42 / 43 / 44 | Follow-up evaluation |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 32132181 | 32132182 / 32132183 / 32132184 | 32132329 |
| Qwen3-8B | 32132185 | 32132186 / 32132187 / 32132188 | 32132330 |
| Llama-3.1-8B-Instruct | 32132189 | 32132190 / 32132191 / 32132192 | 32132331 |

Full seeds require their model's canary to finish and verify a saved adapter.
Evaluations require all three full seeds to finish. Each evaluation compares the
new models on both the original 1,024-market test and the 318-market scale holdout,
retaining the original reported model scores beside the new results.

The definitive submission records are `manifests/submission.json` and
`manifests/evaluations.json`; inspect Slurm and the run logs for live status.
`manifests/*_base.json` records restored base revisions and verified file hashes.
Run logs and checkpoints are under `logs/` and `reports/`.

Wikispeedia job 32119916 was requeued on user hold to release its six A100s.
Its step-51 trainer state was checked before interruption, and the handoff is
recorded in `manifests/node302_handoff.json`. It has not been automatically
resumed. Other users' node302 jobs were left alone.

The fixed-history follow-up is implemented in `../fixed_history/`. Its 318
outcome-blinded generation inputs exist, but the 954 new reports still require
generation and review. After all new final adapters are verified, compile that
study with `--replication-20261106` to record the new checkpoint lineage explicitly.
The intervention evaluation cannot run on blank or unreviewed packet templates.
