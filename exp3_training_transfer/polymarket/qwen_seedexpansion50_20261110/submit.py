"""Submit extra seeds held, persist receipts, then install requested priority."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
LARGER=('32179555','32179556','32179557','32187853')


def graph():
    jobs=[]
    for size in (4,8):
        model=f'qwen3_{size}b'
        folder=HERE.parent/f'{model}_matched50_seeds5_20261110'
        for seed in (45,46):
            jobs.append(dict(key=f'{model}_full_{seed}',model_key=model,campaign=str(folder),
                stage='full',seed=seed,script=str(folder/'train_node302_ray_owner.sbatch'),dependencies=[]))
        previous=None
        for seed in (45,46):
            for step in (25,50):
                key=f'{model}_inference_seed_{seed}_step{step}'
                deps=[f'{model}_full_{seed}']+([previous] if previous else [])
                jobs.append(dict(key=key,model_key=model,campaign=str(folder),stage='inference',
                    system=f'seed_{seed}',step=step,script=str(folder/'inference.sbatch'),dependencies=deps))
                previous=key
        jobs.append(dict(key=f'{model}_analysis',model_key=model,campaign=str(folder),stage='analysis',
            script=str(folder/'analyze.sbatch'),dependencies=[previous]))
    return jobs


def command(j, ids):
    p=j['campaign'];key=j['key']
    cmd=['sbatch','--parsable','--hold','--job-name=q50-extra-'+key,
         f'--output={p}/logs/{key}_%j.out',f'--error={p}/logs/{key}_%j.err']
    if j['dependencies']:cmd.append('--dependency=afterok:'+':'.join(ids[k] for k in j['dependencies']))
    if j['stage']=='full':cmd.append(f'--export=ALL,MODEL_KEY={j["model_key"]},STAGE=full,SEED={j["seed"]}')
    if j['stage']=='inference':cmd.append(f'--export=ALL,SYSTEM_KEY={j["system"]},QWEN_CHECKPOINT_STEP={j["step"]}')
    return cmd+[j['script']]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dry-run',action='store_true');args=ap.parse_args()
    ids={};jobs=[]
    if args.dry_run:
        for i,j in enumerate(graph()):
            print(json.dumps(command(j,ids)));ids[j['key']]=str(99000000+i)
        return
    for size in (4,8):
        p=HERE.parent/f'qwen3_{size}b_matched50_seeds5_20261110'
        if (p/'submission.json').exists():raise FileExistsError(p/'submission.json')
        for item in json.loads((p/'registration.json').read_text())['artifacts']:
            if hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()!=item['sha256']:
                raise ValueError('Frozen artifact changed: '+item['path'])
    # Refuse to alter running work or replace a dependency installed by another worker.
    for jid in LARGER:
        state=subprocess.check_output(['scontrol','show','job',jid],text=True)
        if 'JobState=PENDING' not in state or 'Reason=JobHeldUser' not in state or 'Dependency=(null)' not in state:
            raise ValueError('Priority target changed: '+jid+' '+state)
    with (HERE/'submission_receipts.jsonl').open('x') as f:
        for j in graph():
            Path(j['campaign'],'logs').mkdir(exist_ok=True)
            cmd=command(j,ids)
            jid=subprocess.check_output(cmd,text=True).strip().split(';')[0]
            if not jid.isdigit():raise ValueError(jid)
            ids[j['key']]=jid
            rec=dict(j,job_id=jid,command=cmd,submitted_at=datetime.now(timezone.utc).isoformat())
            f.write(json.dumps(rec)+'\n');f.flush();os.fsync(f.fileno());jobs.append(rec)
            print(j['key'],jid,flush=True)
    for size in (4,8):
        model=f'qwen3_{size}b';folder=HERE.parent/f'{model}_matched50_seeds5_20261110'
        parent=HERE.parent/f'{model}_matched50_20261109'
        reused=[dict(j,reused=True) for j in json.loads((parent/'submission.json').read_text())['jobs'] if j['stage']=='full']
        with (folder/'submission.json').open('x') as f:
            json.dump(dict(status='submitted',original_campaign=str(parent),new_seeds=[45,46],
                seeds=[42,43,44,45,46],jobs=reused+[j for j in jobs if j['model_key']==model]),f,indent=2)
    with (HERE/'submission.json').open('x') as f:
        json.dump(dict(status='submitted_held',jobs=jobs),f,indent=2)
    training=[j['job_id'] for j in jobs if j['stage']=='full']
    dependency='afterany:'+':'.join(training)
    amendment=dict(created_at=datetime.now(timezone.utc).isoformat(),reason='User requested two extra seeds for 4B/8B prioritized above queued 32B/72B',
        new_training_jobs=training,larger_model_entry_jobs=list(LARGER),dependency=dependency,
        semantics='All four new training attempts terminate before larger-model entry jobs become eligible; existing 72B serial dependencies preserved.',updates=[])
    path=HERE/'priority_amendment.json'
    for jid in LARGER:
        subprocess.run(['scontrol','update',f'JobId={jid}',f'Dependency={dependency}'],check=True)
        amendment['updates'].append({'job_id':jid,'after':subprocess.check_output(['scontrol','show','job',jid],text=True)})
        path.write_text(json.dumps(amendment,indent=2)+'\n')
    for j in reversed(jobs):subprocess.run(['scontrol','release',j['job_id']],check=True)
    for jid in LARGER:subprocess.run(['scontrol','release',jid],check=True)
    amendment['status']='installed_and_released'
    amendment['verified_queue']=subprocess.check_output(['squeue','-h','-j',','.join(training+list(LARGER)),'-o','%i|%T|%E|%R'],text=True)
    path.write_text(json.dumps(amendment,indent=2)+'\n')
    (HERE/'submission.json').write_text(json.dumps(dict(status='submitted',jobs=jobs),indent=2)+'\n')
    print(amendment['verified_queue'],flush=True)


if __name__=='__main__':main()
