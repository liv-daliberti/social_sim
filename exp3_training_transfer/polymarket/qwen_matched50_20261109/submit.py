"""Submit twelve fresh trajectories and their matched evaluations, after current work."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
SIZES=(4,8,14,32)
PREVIOUS=['32175335','32179308']


def graph():
    jobs=[]
    for size in SIZES:
        model=f'qwen3_{size}b'
        campaign=HERE.parent/f'{model}_matched50_20261109'
        def add(key,stage,script,dependencies,**kwargs):
            jobs.append(dict(key=f'{model}_{key}',local_key=key,model_key=model,campaign=str(campaign),
                stage=stage,script=str(campaign/script),dependencies=dependencies,**kwargs))
        prep=f'{model}_prepare'
        add('prepare','prepare','prepare.sbatch',[])
        for seed in (42,43,44):
            add(f'full_{seed}','full','train_node302_ray_owner.sbatch',[prep],seed=seed,previous_jobs=PREVIOUS)
        previous=f'{model}_inference_base'
        add('inference_base','inference','inference.sbatch',[prep],system='base',step=50,previous_jobs=PREVIOUS)
        for seed in (42,43,44):
            for step in (25,50):
                key=f'inference_seed_{seed}_step{step}'
                add(key,'inference','inference.sbatch',[f'{model}_full_{seed}',previous],system=f'seed_{seed}',step=step)
                previous=f'{model}_{key}'
        add('analysis','analysis','analyze.sbatch',[j['key'] for j in jobs if j['model_key']==model and j['stage']=='inference'])
    jobs.append(dict(key='combined_analysis',stage='combined',script=str(HERE/'analyze.sbatch'),
        dependencies=[f'qwen3_{size}b_analysis' for size in SIZES]))
    return jobs


def command(item,ids):
    folder=Path(item.get('campaign',HERE))
    cmd=['sbatch','--parsable','--hold','--job-name=q50-'+item['key'],
         f'--output={folder}/logs/{item["key"]}_%j.out',f'--error={folder}/logs/{item["key"]}_%j.err']
    dependencies=[ids[k] for k in item['dependencies']]+item.get('previous_jobs',[])
    if dependencies:cmd.append('--dependency=afterok:'+':'.join(dependencies))
    if item['stage']=='full':cmd.append(f'--export=ALL,MODEL_KEY={item["model_key"]},STAGE=full,SEED={item["seed"]}')
    if item['stage']=='inference':cmd.append(f'--export=ALL,SYSTEM_KEY={item["system"]},QWEN_CHECKPOINT_STEP={item["step"]}')
    return cmd+[item['script']]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dry-run',action='store_true');args=parser.parse_args()
    ids={};jobs=[]
    if args.dry_run:
        for i,item in enumerate(graph()):
            print(json.dumps(command(item,ids)));ids[item['key']]=str(91000000+i)
        return
    registration=json.loads((HERE/'registration.json').read_text())
    for artifact in registration['artifacts']:
        if hashlib.sha256(Path(artifact['path']).read_bytes()).hexdigest()!=artifact['sha256']:
            raise ValueError('Registered coordinator source changed: '+artifact['path'])
    for size in SIZES:
        folder=HERE.parent/f'qwen3_{size}b_matched50_20261109'
        if (folder/'submission.json').exists():raise FileExistsError(folder/'submission.json')
        for artifact in json.loads((folder/'registration.json').read_text())['artifacts']:
            if hashlib.sha256(Path(artifact['path']).read_bytes()).hexdigest()!=artifact['sha256']:
                raise ValueError('Registered campaign source changed: '+artifact['path'])
    with (HERE/'submission_receipts.jsonl').open('x') as stream:
        for item in graph():
            Path(item.get('campaign',HERE),'logs').mkdir(exist_ok=True)
            cmd=command(item,ids)
            job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
            if not job.isdigit():raise ValueError('Unexpected scheduler ID')
            ids[item['key']]=job
            record=dict(item,job_id=job,command=cmd,submitted_at=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(record)+'\n');stream.flush();os.fsync(stream.fileno())
            jobs.append(record);print(item['key'],job,flush=True)
    for size in SIZES:
        key=f'qwen3_{size}b';folder=HERE.parent/f'{key}_matched50_20261109'
        with (folder/'submission.json').open('x') as stream:
            json.dump(dict(status='submitted',jobs=[j for j in jobs if j.get('model_key')==key]),stream,indent=2)
    with (HERE/'submission.json').open('x') as stream:
        json.dump(dict(status='submitted',jobs=jobs,previous_jobs=PREVIOUS),stream,indent=2)
    for job in ids.values():subprocess.run(['scontrol','release',job],check=True)


if __name__=='__main__':main()
