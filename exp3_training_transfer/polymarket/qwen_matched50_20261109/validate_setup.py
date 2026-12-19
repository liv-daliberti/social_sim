"""CPU checks for checkpoint pairing, completion failures, and launch dependencies."""
from pathlib import Path
import ast
import importlib.util
import json
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
POLY=HERE.parent
sys.path.insert(0,str(HERE))
import submit


def main():
    jobs=submit.graph();seen=set()
    assert len(jobs)==49
    assert len([j for j in jobs if j['stage']=='full'])==12
    assert len([j for j in jobs if j['stage']=='inference'])==28
    for job in jobs:
        assert set(job['dependencies'])<=seen
        seen.add(job['key'])
        if job['stage']=='full' or job.get('system')=='base':assert job['previous_jobs']==['32175335','32179308']
    for size in (4,8,14,32):
        d=POLY/f'qwen3_{size}b_matched50_20261109'
        for f in d.glob('*.py'):ast.parse(f.read_text(),filename=str(f))
        for f in list(d.glob('*.sh'))+list(d.glob('*.sbatch')):subprocess.run(['bash','-n',str(f)],check=True)
        original=POLY/'short25_20261109'/f'qwen3_{size}b_trainer.py' if size in (4,8) else POLY/f'qwen3_{size}b_short25_20261109/run_mechanism_rl_ray_owner.py'
        expected=original.read_text().replace('25 * args.rollout_batch_size * args.num_samples - 1','50 * args.rollout_batch_size * args.num_samples - 1').replace('Stop after 25 full rounds','Stop after 50 full rounds')
        assert (d/'run_mechanism_rl_ray_owner.py').read_text()==expected
        assert (d/'verify_completion.py').read_bytes()==(HERE/'verify_completion_template.py').read_bytes()
        assert (d/'analyze_matched.py').read_bytes()==(HERE/'analyze_matched_template.py').read_bytes()
        pairs={(j['seed'] if 'seed' in j else int(j['system'][5:]),j['step']) for j in jobs if j.get('model_key')==f'qwen3_{size}b' and j['stage']=='inference' and j.get('system')!='base'}
        assert pairs=={(seed,step) for seed in (42,43,44) for step in (25,50)}
    d=POLY/'qwen3_4b_matched50_20261109';sys.path.insert(0,str(d))
    import verify_completion as verify
    import extension as ext
    import torch
    from safetensors.torch import save_file
    def must_fail(call,label):
        try:call()
        except (ValueError,KeyError,FileNotFoundError):return
        raise AssertionError('Accepted invalid '+label)
    with tempfile.TemporaryDirectory(prefix='qwen50-validation-') as temporary:
        parent=Path(temporary);campaign=parent/'campaign';root=campaign/'reports/full_qwen3_4b_seed42_j123'
        root.mkdir(parents=True)
        text="'misc/global_step': 50.0\n'misc/query_step': 6400.0\n'misc/policy_sgd_step': 400.0\n'misc/pi_beta_version': 50.0\n\n"
        text+="'train/policy_grad_norm_nan': 0.0\n 'train/policy_grad_norm_inf': 0.0\n"
        (root/'train.log').write_text(text)
        for step in (25,50,51):
            folder=root/f'debug_test/saved_models/step_{step:05d}';folder.mkdir(parents=True)
            # Exercise both existing safetensors and ZeRO3 binary normalization.
            state={'layer.lora_B.weight':torch.full((2,2),1.0 if step==25 else 2.0)}
            if step==25:save_file(state,str(folder/'adapter_model.safetensors'))
            else:torch.save(state,folder/'adapter_model.bin')
            (folder/'adapter_config.json').write_text('{"r":32}')
        done=verify.verify(root)
        assert done['training_rounds']==50 and done['sampled_responses']==6400 and done['step50_matches_final']
        assert not done['step25_equals_step50']
        (root/'completion.json').write_text(json.dumps(done))
        (root/'base_manifest.json').write_text('{}')
        (root/'dataset_manifest.json').write_text('{}')
        data=parent/'data/exp3b_registered';data.mkdir(parents=True);(data/'manifest.json').write_text('{}')
        spec={'training_jobs':{'42':'123'},'base':{'sha256':ext.study.sha(root/'base_manifest.json')}}
        paths=[]
        for step in (25,50):
            ext.CHECKPOINT_STEP=step
            resolved=ext.resolve_adapter(spec,'qwen3_4b','seed_42',campaign)
            assert resolved['trajectory_step']==step and resolved['run_training_rounds']==50
            assert resolved['path'].endswith(f'step_{step:05d}')
            paths.append(resolved['path'])
        assert paths[0]!=paths[1]
        ext.CHECKPOINT_STEP=25
        swapped=json.loads(json.dumps(done));swapped['checkpoints']['25']=swapped['checkpoints']['50']
        (root/'completion.json').write_text(json.dumps(swapped))
        must_fail(lambda:ext.resolve_adapter(spec,'qwen3_4b','seed_42',campaign),'swapped checkpoints')
        (root/'completion.json').write_text(json.dumps(done))
        (root/'train.log').write_text(text.replace("'misc/global_step': 50.0","'misc/global_step': 49.0"))
        must_fail(lambda:verify.verify(root),'incomplete training')
        (root/'train.log').write_text(text)
        final=root/'debug_test/saved_models/step_00051/adapter_model.bin'
        torch.save({'layer.lora_B.weight':torch.full((2,2),3.0)},final)
        must_fail(lambda:verify.verify(root),'changed final checkpoint')
    print('PASS: 12 fresh runs; 24 paired trained evaluations; unchanged trainer except stopping budget; syntax; checkpoint25/50 resolution; normalization; swapped/incomplete/corrupt checkpoint rejection.')


if __name__=='__main__':main()
