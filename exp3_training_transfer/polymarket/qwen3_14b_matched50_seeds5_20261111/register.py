"""Freeze this exploratory extension before its first model output."""
from pathlib import Path
import sys
from config import MODEL_ID, REVISION, SEEDS, TEMPLATE

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent/'fixed_history'))
import incremental as parent
import study


def main():
    plan, m = parent.load(parent.HERE/'artifacts/frozen_incremental_20261106')
    assert len(plan) == 1580 and m['n_markets'] == 316
    for name in ['plan.jsonl', 'registration.json', 'manifest.json']:
        if (HERE/name).exists():
            raise FileExistsError(HERE/name)
    files = list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch')) + list(HERE.glob('*.sh')) + [HERE/'PROTOCOL.md',HERE/'base_manifest.json']
    old = HERE.parent/'qwen3_14b_matched50_20261109'
    files += [old/'registration.json', old/'manifest.json', old/'submission.json']
    files += list((old/'results').rglob('completion.json')) + list((old/'results').rglob('manifest.json'))
    files += list((old/'reports').glob('full_*/completion.json'))
    files += list((old/'results').rglob('*.jsonl'))
    files += list((old/'reports').glob('full_*/base_manifest.json'))
    files += list((old/'reports').glob('full_*/dataset_manifest.json'))
    files += [Path(a['path']) for a in m['frozen_artifacts']]
    files += list((REPO/'.runtime/oat/oat').rglob('*.py'))
    files += [REPO/'exp3_training_transfer/mechanism_family/run_mechanism_rl.py',
              REPO/'exp3_training_transfer/mechanism_family/output_contract.py',
              REPO/'exp3_training_transfer/biased_news/forecast_scoring.py',
              REPO/'.runtime/oat_env.sh', HERE.parent/'reports/exp3b_baselines.json']
    data = HERE.parent/'data/exp3b_registered'
    files += [data/name for name in ['manifest.json', 'train.tasks.jsonl', 'dev.tasks.jsonl', 'test.tasks.jsonl']]
    study.write_new(HERE/'plan.jsonl', plan, lines=True)
    files.append(HERE/'plan.jsonl')
    result = dict(status='registered_exploratory_extension', created_at=parent.now(),
        model_id=MODEL_ID, revision=REVISION, template=TEMPLATE, seeds=list(SEEDS),
        training_rounds=50, evaluation_steps=[25,50], fresh_uninterrupted=True, prompt_presentations=800, sampled_responses=6400, n_markets=316, n_prompts=1580, n_draws=86900, new_seeds=[45,46], reused_seeds=[42,43,44], original_campaign=str(old), extension_after_observing_three_seed_results=True,
        historical_cohorts={'test1024': {'markets':1024,'draws_per_market':1,'temperature':0},
                            'scale318': {'markets':318,'draws_per_market':5,'temperature':.7}},
        materials_release=m['release'], decoding=study.DECODING,
        artifacts=[parent.artifact(p) for p in sorted(set(files))])
    study.write_new(HERE/'registration.json', result)
    study.write_new(HERE/'manifest.json', result)
    print('Registered Qwen3-14B: base + five seeds 42-46 at checkpoints 25/50, 86,900 evidence draws and historical evaluations')


if __name__ == '__main__':
    main()
