"""Submit a frozen complete campaign with durable receipts and a canary barrier."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from config import MODEL_KEY, SEEDS

HERE=Path(__file__).resolve().parent


def graph():
    jobs=[dict(key='prepare',stage='prepare',script='prepare.sbatch',dependencies=[]),
          dict(key='canary',stage='canary',script='train.sbatch',dependencies=['prepare'],seed=42)]
    previous='canary'
    for seed in SEEDS:
        key=f'full_{seed}'
        jobs.append(dict(key=key,stage='full',script='train.sbatch',dependencies=[previous],seed=seed))
        previous=key
    jobs.append(dict(key='inference_base',stage='inference',script='inference.sbatch',dependencies=['prepare'],system='base'))
    previous='inference_base'
    for seed in SEEDS:
        key=f'inference_seed_{seed}'
        jobs.append(dict(key=key,stage='inference',script='inference.sbatch',
            dependencies=[f'full_{seed}',previous],system=f'seed_{seed}'))
        previous=key
    jobs.append(dict(key='analysis',stage='analysis',script='analyze.sbatch',
        dependencies=[j['key'] for j in jobs if j['stage']=='inference']))
    return jobs


def command(item,ids):
    label=item['key']
    cmd=['sbatch','--parsable','--job-name=qwen72-'+label,
         f'--output={HERE}/logs/{label}_%j.out',f'--error={HERE}/logs/{label}_%j.err']
    if item['dependencies']:cmd.append('--dependency=afterok:'+':'.join(ids[k] for k in item['dependencies']))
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


if __name__=='__main__':main()
