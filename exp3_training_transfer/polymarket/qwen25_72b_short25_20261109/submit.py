"""Submit a frozen complete campaign with durable receipts and a model-preparation barrier."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from config import MODEL_KEY, SEEDS

HERE=Path(__file__).resolve().parent


def graph():
    jobs=[dict(key='prepare',stage='prepare',script='prepare.sbatch',dependencies=[])]
    previous_training=None
    for seed in SEEDS:
        dependencies=['prepare']+([previous_training] if previous_training else [])
        jobs.append(dict(key=f'full_{seed}',stage='full',script='train_node302_ray_owner.sbatch',dependencies=dependencies,seed=seed,
                         afterany_existing=['32175317','32175307'] if previous_training is None else []))
        previous_training=f'full_{seed}'
    jobs.append(dict(key='inference_base',stage='inference',script='inference.sbatch',dependencies=['prepare'],system='base',afterany_existing=['32175695','32175691']))
    previous='inference_base'
    for seed in SEEDS:
        key=f'inference_seed_{seed}'
        jobs.append(dict(key=key,stage='inference',script='inference.sbatch',
            dependencies=[f'full_{seed}',previous],system=f'seed_{seed}'))
        previous=key
    jobs.append(dict(key='analysis',stage='analysis',script='analyze.sbatch',
        dependencies=[j['key'] for j in jobs if j['stage']=='inference']))
    jobs.append(dict(key='combined_comparison',stage='comparison',script='combine.sbatch',dependencies=['analysis'],afterok_existing=['32175335']))
    return jobs


def command(item,ids):
    label=item['key']
    cmd=['sbatch','--parsable','--hold','--job-name=q72-25-'+label,
         f'--output={HERE}/logs/{label}_%j.out',f'--error={HERE}/logs/{label}_%j.err']
    afterok=[ids[k] for k in item['dependencies']]+item.get('afterok_existing',[])
    dependencies=(['afterok:'+':'.join(afterok)] if afterok else [])
    if item.get('afterany_existing'):dependencies.append('afterany:'+':'.join(item['afterany_existing']))
    if dependencies:cmd.append('--dependency='+','.join(dependencies))
    if item['stage'] in ['canary','full']:
        cmd.append(f'--export=ALL,MODEL_KEY={MODEL_KEY},STAGE={item["stage"]},SEED={item["seed"]}')
    if 'system' in item:cmd.append('--export=ALL,SYSTEM_KEY='+item['system'])
    if item['stage']=='canary':cmd.append('--time=06:00:00')
    return cmd+[str(HERE/item['script'])]


def main():
    p=argparse.ArgumentParser();p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    ids={};jobs=[]
    if a.dry_run:
        for i,item in enumerate(graph()):
            print(json.dumps(command(item,ids)));ids[item['key']]=str(90000000+i)
        return
    # Validate every frozen source before the first submission; no base download
    # is required yet. Later jobs repeat validation against the same hashes.
    import extension as ext
    registration=ext.read(HERE/'registration.json')
    for item in registration['artifacts']:
        if ext.study.sha(item['path'])!=item['sha256']:raise ValueError('Registered artifact changed: '+item['path'])
    (HERE/'logs').mkdir(exist_ok=True)
    with (HERE/'submission_receipts.jsonl').open('x') as f:
        for item in graph():
            cmd=command(item,ids)
            job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
            if not job.isdigit():raise ValueError('Unexpected Slurm job ID')
            ids[item['key']]=job
            record=dict(item,job_id=job,command=cmd,submitted_at=datetime.now(timezone.utc).isoformat())
            f.write(json.dumps(record)+'\n');f.flush();os.fsync(f.fileno());jobs.append(record)
            print(item['key'],job,flush=True)
    ext.study.write_new(HERE/'submission.json',dict(status='submitted',jobs=jobs,
        preparation_job=ids['prepare'],submitted_at=datetime.now(timezone.utc).isoformat()))
    for job in ids.values():subprocess.run(['scontrol','release',job],check=True)


if __name__=='__main__':main()
