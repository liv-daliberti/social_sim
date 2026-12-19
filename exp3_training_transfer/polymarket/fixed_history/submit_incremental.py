"""Submit each planned forecast system with only its own training dependency."""
import json
import fcntl
import subprocess
import incremental as inc
import study

here=inc.HERE
plan=here/'artifacts/frozen_incremental_20261106'
results=here/'artifacts/incremental_results_20261106'
_,manifest=inc.load(plan)
results.mkdir(parents=True,exist_ok=True)
logs=results/'logs';logs.mkdir(exist_ok=True)
reservation=results/'submission_started.json'
if not reservation.exists():
    study.write_new(reservation,dict(started_at=inc.now(),plan_manifest_sha256=study.sha(plan/'manifest.json')))
if inc.read(reservation)['plan_manifest_sha256']!=study.sha(plan/'manifest.json'):
    raise ValueError('Submission design changed')
lock=(results/'submission.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if (results/'submission.json').exists():raise FileExistsError('Already submitted')
receipts=results/'submission_receipts.jsonl'
jobs=study.read_jsonl(receipts) if receipts.exists() else []
with receipts.open('a') as receipt:
    for model,spec in manifest['roster'].items():
        for system in study.SYSTEMS:
            if any(j.get('model')==model and j.get('system')==system for j in jobs):continue
            cmd=['sbatch','--parsable',f'--job-name=fh-{model}-{system}',
                f'--output={logs}/{model}_{system}_%j.out',f'--error={logs}/{model}_{system}_%j.err',
                f'--export=ALL,MODEL_KEY={model},SYSTEM_KEY={system}']
            if system!='base':
                seed=system[5:];training_job=spec['training_jobs'][seed]
                completion=inc.CAMPAIGN/'reports'/f'full_{model}_seed{seed}_j{training_job}'/'completion.json'
                if completion.exists():inc.resolve_adapter(spec,model,system)
                else:cmd.append('--dependency=afterok:'+training_job)
            cmd.append(str(here/'run_incremental.sbatch'))
            job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
            item=dict(model=model,system=system,job_id=job,command=cmd,submitted_at=inc.now())
            jobs.append(item);receipt.write(json.dumps(item)+'\n');receipt.flush()
            print(json.dumps(dict(model=model,system=system,job_id=job)),flush=True)
    cmd=['sbatch','--parsable','--job-name=fh-final-analysis',f'--output={logs}/analysis_%j.out',
         f'--error={logs}/analysis_%j.err','--dependency=afterok:'+':'.join(j['job_id'] for j in jobs),
         str(here/'analyze_incremental.sbatch')]
    job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
    item=dict(stage='analysis',job_id=job,command=cmd,submitted_at=inc.now())
    jobs.append(item);receipt.write(json.dumps(item)+'\n');receipt.flush()
    print(json.dumps(dict(stage='analysis',job_id=job)),flush=True)
study.write_new(results/'submission.json',dict(status='submitted',submitted_at=inc.now(),
    plan_manifest_sha256=study.sha(plan/'manifest.json'),jobs=jobs))
