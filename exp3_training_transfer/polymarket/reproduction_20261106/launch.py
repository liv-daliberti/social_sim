"""Submit all nine reproduction seeds behind model-specific runtime canaries."""
import argparse
import json
import subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    ledger=HERE/'manifests/submission.json'
    if ledger.exists():raise RuntimeError('Submission ledger exists; inspect before any resubmission')
    jobs=[]
    for model in ['qwen3_4b','qwen3_8b','llama3_1_8b']:
        gpus=1 if model=='qwen3_4b' else 2
        memory='64G' if gpus==1 else '96G'
        canary=None
        for stage,seed in [('canary',42),('full',42),('full',43),('full',44)]:
            command=['sbatch','--parsable','--partition=mltheory','--account=mltheory','--nodelist=node302',
                f'--gres=gpu:a100:{gpus}',f'--mem={memory}','--cpus-per-task=8',
                '--time='+('03:00:00' if stage=='canary' else '24:00:00'),
                f'--job-name=exp4r-{model}-{stage}-s{seed}',
                f'--output={HERE}/logs/{model}_{stage}_s{seed}_%j.out',
                f'--error={HERE}/logs/{model}_{stage}_s{seed}_%j.err',
                f'--export=ALL,MODEL_KEY={model},SEED={seed},STAGE={stage}']
            if stage=='full':command.append('--dependency=afterok:'+str(canary or 'CANARY'))
            command.append(str(HERE/'train.sbatch'))
            job=subprocess.check_output(command,text=True).strip().split(';')[0] if args.execute else None
            if stage=='canary':canary=job
            jobs.append(dict(model=model,stage=stage,seed=seed,job_id=job,command=command))
            if args.execute:ledger.write_text(json.dumps(dict(status='submitting',jobs=jobs),indent=2)+'\n')
            print(json.dumps(jobs[-1]),flush=True)
    if args.execute:ledger.write_text(json.dumps(dict(status='submitted',jobs=jobs),indent=2)+'\n')

if __name__=='__main__':main()
