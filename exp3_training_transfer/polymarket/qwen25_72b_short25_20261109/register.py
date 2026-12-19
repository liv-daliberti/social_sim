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
    files = list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch')) + list(HERE.glob('*.sh')) + [HERE/'PROTOCOL.md']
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
        training_rounds=25, prompt_presentations=400, sampled_responses=3200, n_markets=316, n_prompts=1580, n_draws=31600,
        comparison_kind='exploratory_cross_generation_addition',
        training_execution={'gpus':8,'actor_tensor_parallel':4,'learner_ranks':4,'rollout_batch_size_per_device':4,'node':'node302'},
        inference_execution={'gpus':8,'tensor_parallel':8,'node':'node105','per_process_compiler_caches':True,'worker_start_method':'spawn'},
        historical_cohorts={'test1024': {'markets':1024,'draws_per_market':1,'temperature':0},
                            'scale318': {'markets':318,'draws_per_market':5,'temperature':.7}},
        materials_release=m['release'], decoding=study.DECODING,
        artifacts=[parent.artifact(p) for p in sorted(set(files))])
    study.write_new(HERE/'registration.json', result)
    study.write_new(HERE/'manifest.json', result)
    print('Registered Qwen2.5-72B-Instruct: base + seeds 42/43/44, 31,600 updating draws and both historical evaluations')


if __name__ == '__main__':
    main()
