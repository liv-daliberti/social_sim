"""Persist the complete dependency graph under hold, then release it."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'qwen3_14b_matched50_20261109'

def main():
    assert (HERE/'registration.json').is_file()
    assert not (HERE/'submission.json').exists(), 'Already submitted'
    original=json.loads((PARENT/'submission.json').read_text())
    jobs=[dict(j,reused=True) for j in original['jobs'] if j['stage']=='full']
    assert sorted(j['seed'] for j in jobs)==[42,43,44]
    ids={}
    def save(status):
        payload=dict(status=status,original_campaign=str(PARENT),seeds=[42,43,44,45,46],new_seeds=[45,46],jobs=jobs)
        tmp=HERE/'submission.json.tmp';tmp.write_text(json.dumps(payload,indent=2)+'\n');tmp.replace(HERE/'submission.json')
    def add(key,stage,script,deps=(),seed=None,step=None):
        cmd=['sbatch','--parsable','--hold','--nice=0','--job-name=q14-extra-'+key,
             '--output='+str(HERE/'logs'/f'{key}_%j.out'),'--error='+str(HERE/'logs'/f'{key}_%j.err')]
        if deps:cmd+=['--dependency=afterok:'+':'.join(ids[k] for k in deps)]
        env=[]
        if stage=='full':env=['MODEL_KEY=qwen3_14b','STAGE=full','SEED='+str(seed)]
        if stage=='inference':env=['SYSTEM_KEY=seed_'+str(seed),'QWEN_CHECKPOINT_STEP='+str(step)]
        if env:cmd+=['--export=ALL,'+','.join(env)]
        cmd+=[str(HERE/script)]
        jid=subprocess.check_output(cmd,text=True).strip().split(';')[0];assert jid.isdigit()
        r=dict(key=key,stage=stage,script=script,dependencies=list(deps),job_id=jid,command=cmd,submitted_at=datetime.now(timezone.utc).isoformat())
        if seed is not None:r['seed']=seed
        if step is not None:r.update(system=f'seed_{seed}',step=step)
        jobs.append(r);ids[key]=jid;save('submitting_held')
    try:
        add('prepare','prepare','prepare.sbatch')
        for seed in (45,46):add(f'full_{seed}','full','train_node302_ray_owner.sbatch',['prepare'],seed=seed)
        evals=[]
        for seed in (45,46):
            previous=f'full_{seed}'
            for step in (50,25):
                key=f'eval_{seed}_step{step}'
                add(key,'inference','inference.sbatch',[previous],seed=seed,step=step)
                evals.append(key);previous=key
        add('analysis','analysis','analyze.sbatch',evals)
        save('submitted_held')
        # Validate legacy lineage before releasing any newly submitted work.
        import extension as ext
        _,m=ext.load(HERE)
        for step in (25,50):
            ext.CHECKPOINT_STEP=step
            for seed in (42,43,44):
                ext.resolve_adapter(m['roster'][ext.MODEL_KEY],ext.MODEL_KEY,f'seed_{seed}')
        subprocess.run(['scontrol','release',','.join(ids.values())],check=True)
        save('submitted')
        print(json.dumps(ids,indent=2))
    except Exception:
        if ids:subprocess.run(['scancel']+list(ids.values()),check=False)
        save('submission_failed_cancelled');raise
if __name__=='__main__':main()
