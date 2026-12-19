"""Bind retained adapters to an explicit lineage and training job."""
from pathlib import Path
import argparse
import common

def register(model,seed,job,root,step,lineage):
    base=common.ORIGINAL/'manifests'/f'{model}_base.json'
    key=f'{lineage}_{model}_seed{seed}_step{step:03d}' if step else f'original_{model}_base'
    item=dict(key=key,model_key=model,system=f'seed_{seed}' if step else 'base',seed=seed if step else None,step=step,lineage=lineage,base_manifest_sha256=common.ext.study.sha(base))
    if step:
        paths=list(root.glob(f'debug_*/saved_models/step_{step:05d}'))
        if len(paths)!=1:raise ValueError('Expected checkpoint missing: '+str(root)+' step '+str(step))
        folder=paths[0]
        item.update(path=str(folder),training_root=str(root),training_job=job,files_sha256={name:common.ext.study.sha(folder/name) for name in ['adapter_model.safetensors','adapter_config.json','config.json']})
    path=common.HERE/'items'/(key+'.json')
    if path.exists():
        if common.ext.read(path)!=item:raise ValueError('Registered checkpoint changed')
    else:common.ext.study.write_new(path,item)
    return path

def main():
    p=argparse.ArgumentParser();p.add_argument('--model-key',required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    common.check_sources();ledger=common.ext.read(common.HERE/'submission.json')
    job=next(j['job_id'] for j in ledger['training'] if j['model_key']==a.model_key and j['seed']==a.seed)
    root=common.HERE/'reports'/f'full_{a.model_key}_seed{a.seed}_j{job}'
    done=common.ext.read(root/'completion.json')
    if done['status']!='complete' or done['final_step']!=26 or done.get('training_rounds')!=25:raise ValueError('Replay incomplete')
    for step in common.ext.read(common.HERE/'manifest.json')['evaluation_steps']:
        f=register(a.model_key,a.seed,job,root,step,'short25');common.resolve(f);print(f,flush=True)

if __name__=='__main__':main()
