"""Submit corrected fresh 72B trajectories and their matched evaluations."""
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent


def graph():
    jobs = [dict(key='prepare', stage='prepare', script='prepare.sbatch', dependencies=[])]
    previous = 'prepare'
    for seed in (42, 43, 44):
        key = f'full_{seed}'
        jobs.append(dict(key=key, stage='full', seed=seed,
                         script='train_node302_ray_owner.sbatch', dependencies=[previous]))
        previous = key
    jobs.append(dict(key='inference_base', stage='inference', system='base', step=50,
                     script='inference.sbatch', dependencies=['prepare']))
    previous = 'inference_base'
    for seed in (42, 43, 44):
        for step in (25, 50):
            key = f'inference_seed_{seed}_step{step}'
            jobs.append(dict(key=key, stage='inference', system=f'seed_{seed}', step=step,
                             script='inference.sbatch', dependencies=[f'full_{seed}', previous]))
            previous = key
    jobs.append(dict(key='analysis', stage='analysis', script='analyze.sbatch',
                     dependencies=[j['key'] for j in jobs if j['stage'] == 'inference']))
    return jobs


def main():
    import extension
    extension.validate()
    (HERE / 'logs').mkdir(exist_ok=True)
    ids, records = {}, []
    # Hold all jobs until the complete roster is durable; no old campaign dependencies.
    with (HERE / 'submission_receipts.jsonl').open('x') as stream:
        for item in graph():
            key = item['key']
            cmd = ['sbatch', '--parsable', '--hold', '--job-name=q72-50-' + key,
                   f'--output={HERE}/logs/{key}_%j.out', f'--error={HERE}/logs/{key}_%j.err']
            if item['dependencies']:
                cmd.append('--dependency=afterok:' + ':'.join(ids[k] for k in item['dependencies']))
            if item['stage'] == 'full':
                cmd.append(f'--export=ALL,MODEL_KEY=qwen25_72b,STAGE=full,SEED={item["seed"]}')
            if item['stage'] == 'inference':
                cmd.append(f'--export=ALL,SYSTEM_KEY={item["system"]},QWEN_CHECKPOINT_STEP={item["step"]}')
            cmd.append(str(HERE / item['script']))
            job = subprocess.check_output(cmd, text=True).strip().split(';')[0]
            if not job.isdigit():
                raise ValueError(job)
            ids[key] = job
            record = dict(item, job_id=job, command=cmd, submitted_at=datetime.now(timezone.utc).isoformat())
            records.append(record)
            stream.write(json.dumps(record) + '\n'); stream.flush(); os.fsync(stream.fileno())
            print(key, job, flush=True)
    with (HERE / 'submission.json').open('x') as f:
        json.dump(dict(status='submitted', jobs=records, source_campaign='fresh_50_rounds_buffer32'), f, indent=2)
    for item in reversed(records):
        subprocess.run(['scontrol', 'release', item['job_id']], check=True)


if __name__ == '__main__':
    main()
