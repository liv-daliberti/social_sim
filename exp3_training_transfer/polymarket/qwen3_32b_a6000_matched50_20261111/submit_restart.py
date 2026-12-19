"""Submit held jobs, persist full provenance, then release the dependency graph."""
from pathlib import Path
from datetime import datetime, timezone
import json
import subprocess

HERE=Path(__file__).resolve().parent

def main():
    assert (HERE/'registration.json').exists()
    assert not (HERE/'submission.json').exists(), 'Already submitted'
    jobs=[];ids={}
    def save(status):
        (HERE/'submission.json').write_text(json.dumps(dict(status=status,jobs=jobs),indent=2)+'\n')
    def add(key,stage,script,deps=(),seed=None,system=None,step=None):
        command=['sbatch','--parsable','--hold','--job-name=q32-a6-'+key,
                 '--output='+str(HERE/'logs'/f'{key}_%j.out'),'--error='+str(HERE/'logs'/f'{key}_%j.err')]
        if deps:command+=['--dependency=afterok:'+':'.join(ids[d] for d in deps)]
        env=[]
        if seed is not None:env+=['MODEL_KEY=qwen3_32b','STAGE='+stage,'SEED='+str(seed)]
        if system is not None:env+=['SYSTEM_KEY='+system,'QWEN_CHECKPOINT_STEP='+str(step)]
        if env:command+=['--export=ALL,'+','.join(env)]
        command+=[str(HERE/script)]
        job_id=subprocess.check_output(command,text=True).strip().split(';')[0]
        assert job_id.isdigit()
        record=dict(key=key,stage=stage,script=script,dependencies=list(deps),job_id=job_id,
                    command=command,submitted_at=datetime.now(timezone.utc).isoformat())
        if seed is not None:record['seed']=seed
        if system is not None:record.update(system=system,step=step)
        jobs.append(record);ids[key]=job_id;save('submitting_held')
    try:
        add('prepare','prepare','prepare.sbatch')
        add('canary','canary','train_node302_ray_owner.sbatch',['prepare'],seed=42)
        for seed in (42,43,44):add(f'full_{seed}','full','train_node302_ray_owner.sbatch',['canary'],seed=seed)
        add('inference_base','inference','inference.sbatch',['canary'],system='base',step=50)
        evaluations=['inference_base']
        for seed in (42,43,44):
            previous='inference_base'
            for step in (25,50):
                key=f'inference_seed_{seed}_step{step}'
                add(key,'inference','inference.sbatch',[f'full_{seed}',previous],system=f'seed_{seed}',step=step)
                evaluations.append(key);previous=key
        add('analysis','analysis','analyze.sbatch',evaluations)
        save('submitted_held')
        subprocess.run(['scontrol','release',','.join(ids.values())],check=True)
        save('submitted')
        print(json.dumps(ids,indent=2))
    except Exception:
        if ids:subprocess.run(['scancel']+list(ids.values()),check=False)
        save('submission_failed_cancelled');raise

if __name__=='__main__':main()
