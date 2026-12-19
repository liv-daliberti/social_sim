"""Submit the selected extension without interrupting any existing runs."""
from pathlib import Path
import json
import subprocess
import datetime
HERE=Path(__file__).resolve().parent

def now():return datetime.datetime.now().astimezone().isoformat()

if __name__=='__main__':
    preparation=json.loads((HERE/'preparation_submission.json').read_text())['job_id']
    jobs=[]
    with (HERE/'submission_receipts.jsonl').open('x') as receipt:
        def submit(stage,script,dependency,seed=None,system=None,extra=()):
            label=stage+('_'+str(seed) if seed is not None else '')+('_'+system if system else '')
            cmd=['sbatch','--parsable','--job-name=llama33-'+label,
                f'--output={HERE}/logs/{label}_%j.out',f'--error={HERE}/logs/{label}_%j.err',
                '--dependency=afterok:'+dependency]
            if stage in ['canary','full']:cmd+=['--export=ALL,MODEL_KEY=llama3_3_70b,STAGE='+stage+',SEED='+str(seed)]
            if system:cmd+=['--export=ALL,SYSTEM_KEY='+system]
            cmd+=list(extra)+[str(HERE/script)]
            job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
            item=dict(stage=stage,seed=seed,system=system,job_id=job,submitted_at=now(),command=cmd)
            jobs.append(item);receipt.write(json.dumps(item)+'\n');receipt.flush();print(label,job,flush=True)
            return job
        canary=submit('canary','train.sbatch',preparation,seed=42,extra=['--time=06:00:00'])
        previous=canary
        for seed in [42,43,44]:previous=submit('full','train.sbatch',previous,seed=seed)
        forecasts=[submit('inference','inference.sbatch',preparation,system='base')]
        for seed in [42,43,44]:
            training=next(j['job_id'] for j in jobs if j['stage']=='full' and j['seed']==seed)
            forecasts.append(submit('inference','inference.sbatch',training+':'+forecasts[-1],system='seed_'+str(seed)))
        submit('analysis','analyze.sbatch',':'.join(forecasts))
    with (HERE/'submission.json').open('x') as f:json.dump(dict(status='submitted',submitted_at=now(),preparation_job=preparation,jobs=jobs),f,indent=2)
