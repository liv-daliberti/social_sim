"""Check 72B buffer budgets, model identity and checkpoint integrity on CPU."""
from pathlib import Path
from collections import deque
import ast
import json
import re
import subprocess
import tempfile
import config
import submit

HERE = Path(__file__).resolve().parent


def main():
    assert config.MODEL_ID == 'Qwen/Qwen2.5-72B-Instruct' and config.TEMPLATE == 'auto'
    old = HERE.parent / 'qwen25_72b_short25_20261109'
    trainer = (HERE / 'run_mechanism_rl_ray_owner.py').read_text()
    assert trainer == (old / 'run_mechanism_rl_ray_owner.py').read_text().replace(
        '25 * args.rollout_batch_size * args.num_samples - 1',
        '50 * args.rollout_batch_size * args.num_samples - 1')
    shell = (HERE / 'train_node302_ray_owner.sh').read_text()
    assert '--pi_buffer_maxlen_per_device 32' in shell
    assert '--rollout_batch_size_per_device 4' in shell
    assert '--num_gpus_per_actor 4' in shell
    assert '--train_batch_size 16' in shell
    for f in HERE.glob('*.py'):
        ast.parse(f.read_text(), filename=str(f))
    for f in list(HERE.glob('*.sh')) + list(HERE.glob('*.sbatch')):
        subprocess.run(['bash', '-n', str(f)], check=True)
    jobs = submit.graph(); seen = set()
    assert len(jobs) == 12
    assert sum(j['stage'] == 'full' for j in jobs) == 3
    assert {(j['system'], j['step']) for j in jobs if j['stage'] == 'inference' and j['system'] != 'base'} == {
        (f'seed_{seed}', step) for seed in (42, 43, 44) for step in (25, 50)}
    for j in jobs:
        assert set(j['dependencies']) <= seen
        assert not j.get('previous_jobs')
        seen.add(j['key'])
    buffer = deque(maxlen=32); updates = 0
    for r in range(1, 51):
        buffer.extend((r, i) for i in range(32))
        assert {t[0] for t in buffer} == {r}
        updates += len(buffer) // 4
        assert updates == 8 * r
    assert updates == 400
    import torch
    from verify_completion import verify
    text = str({'misc/global_step': 50, 'misc/query_step': 6400,
                'misc/policy_sgd_step': 400, 'misc/pi_beta_version': 50,
                'train/policy_grad_norm_nan': 0, 'train/policy_grad_norm_inf': 0})
    with tempfile.TemporaryDirectory(prefix='q72-check-') as temp:
        root = Path(temp); (root / 'train.log').write_text(text)
        for step in (25, 50, 51):
            folder = root / f'debug_test/saved_models/step_{step:05d}'; folder.mkdir(parents=True)
            torch.save({'layer.lora_B.weight': torch.full((2, 2), 1.0 if step == 25 else 2.0)}, folder / 'adapter_model.bin')
        result = verify(root)
        assert result['step50_matches_final'] and not result['step25_equals_step50']
        assert set(result['checkpoints']) == {'25', '50', '51'}
        (root / 'train.log').write_text(text.replace("'misc/policy_sgd_step': 400", "'misc/policy_sgd_step': 792"))
        try:
            verify(root)
        except ValueError:
            pass
        else:
            raise AssertionError('Accepted old doubled-update bug')
    print('PASS: identity, topology, no replay, 400 updates, paired checkpoint normalization, failure rejection, dependency graph and syntax')


if __name__ == '__main__':
    main()
