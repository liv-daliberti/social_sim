"""Exercise five-seed averaging and original-checkpoint provenance without GPUs."""
import copy
import json
from pathlib import Path
import sys

campaign = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(campaign))
import extension as ext
import analyze_core as core

assert ext.SEEDS == (42,43,44,45,46)
assert core.SYSTEMS == ('base','seed_42','seed_43','seed_44','seed_45','seed_46')
old_jobs = ext.read(ext.PARENT/'submission.json')['jobs']
spec = {'training_jobs':{str(j['seed']):j['job_id'] for j in old_jobs if j['stage']=='full'},
        'base':ext.artifact(campaign/'base_manifest.json')}
for step in (25,50):
    ext.CHECKPOINT_STEP=step
    for system in core.SYSTEMS[:4]:
        meta=ext.read(ext.result_dir(system)/'manifest.json')
        hist=ext.read(ext.result_dir(system)/'historical/manifest.json')
        assert meta['checkpoint']==ext.resolve_adapter(spec,ext.MODEL_KEY,system)
        assert hist['checkpoint']==meta['checkpoint']
        assert meta['plan_manifest_sha256']==ext.study.sha(ext.source_campaign(system)/'manifest.json')
        assert hist['registration_sha256']==ext.study.sha(ext.source_campaign(system)/'registration.json')
    for system in core.SYSTEMS[4:]:
        assert ext.result_dir(system)==campaign/'results'/f'step_{step:03d}'/system

# Distinct five-seed fixture: old three always fail, seed45 succeeds, seed46
# fails. Correct trained mean is 1/5, not 1/3 or a mean of group means.
plan=ext.study.read_jsonl(ext.PARENT/'plan.jsonl')
records=[]
for system in core.SYSTEMS:
    for row in plan:
        p=.5
        if system=='seed_45':
            p={'supportive':.7,'opposing':.3}.get(row['branch'],.5)
        records.append(dict(system=system,task_id=row['task_id'],branch=row['branch'],
                            prompt_sha256=row['prompt_sha256'],draws=[p]*5,probability=p))
core.REPORTS=(ext.MODEL_KEY,)
result=core.analyze(plan,{ext.MODEL_KEY:records},repetitions=30)['models'][ext.MODEL_KEY]
assert abs(result['comparisons']['paired_success']['trained_mean']['estimate']-.2)<1e-12
assert result['n_planned_branches']==len(plan)*6
assert set(result['systems'])==set(core.SYSTEMS)
bad=copy.deepcopy(records);bad[-1]['system']='seed_47'
try:
    core.analyze(plan,{ext.MODEL_KEY:bad},repetitions=10)
except ValueError:
    pass
else:
    raise AssertionError('Unregistered seed accepted')
print(json.dumps({'status':'pass','campaign':str(campaign),'checks':[
    'five-seed equal weighting','all six systems included','unexpected seed rejected',
    'both original checkpoints retain exact provenance','new results isolated']}),flush=True)
