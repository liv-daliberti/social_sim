"""Fresh uninterrupted Qwen3 50-round campaign, using frozen materials and the existing inference loop."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from config import MODEL_ID, REVISION, TEMPLATE, SEEDS
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fixed_history'))
import study
study.SYSTEMS = ('base',) + tuple(f'seed_{s}' for s in SEEDS)
import incremental as parent
from run import local_model_files
from evaluate_scale_holdout import format_prompt,generate_draws,aggregate_draws
from incremental import read,now,artifact,validate_records
VERSION='qwen3_14b_matched50_exploratory_v1'
EXECUTION=dict(parent.EXECUTION,tensor_parallel_size=2,gpu_memory_utilization=.90)
MODEL_KEY='qwen3_14b'


CHECKPOINT_STEP=int(os.environ.get('QWEN_CHECKPOINT_STEP','50'))
if CHECKPOINT_STEP not in (25,50):raise ValueError('Only matched checkpoints 25 and 50 are registered')

PARENT = HERE.parent / 'qwen3_14b_matched50_20261109'

def source_campaign(system):
    return PARENT if system in ('base','seed_42','seed_43','seed_44') else HERE

def result_dir(system):
    return source_campaign(system)/'results'/'base' if system=='base' else source_campaign(system)/'results'/f'step_{CHECKPOINT_STEP:03d}'/system


def validate():
    m=read(HERE/'registration.json')
    if m['model_id']!=MODEL_ID or m['revision']!=REVISION:raise ValueError('Registration model identity changed')
    for item in m['artifacts']:
        if study.sha(item['path'])!=item['sha256']:raise ValueError('Registered input changed: '+item['path'])
    base=read(HERE/'base_manifest.json')
    if base['model_id']!=m['model_id'] or base['revision']!=m['revision']:raise ValueError('Wrong base model')
    return m,base


def load(directory):
    m,base=validate()
    rows,source=study.validate_holdout()
    release=Path(m['materials_release'])
    eligible=study.eligible_rows(rows,read(release/'exclusions.json'))
    plan=study.read_jsonl(HERE/'plan.jsonl')
    if plan!=study.make_plan(eligible,study.read_jsonl(release/'reviewed_packets.jsonl')):raise ValueError('Prompts changed')
    ledger=read(HERE/'submission.json')
    jobs={str(j['seed']):j['job_id'] for j in ledger['jobs'] if j['stage']=='full'}
    if set(jobs)!={str(s) for s in SEEDS}:raise ValueError('Training roster incomplete')
    spec=dict(model_id=base['model_id'],template=TEMPLATE,base=artifact(HERE/'base_manifest.json'),training_jobs=jobs)
    return plan,dict(roster={MODEL_KEY:spec},plan_sha256=study.sha(HERE/'plan.jsonl'),
        decoding=study.DECODING,n_markets=len(eligible))


def resolve_adapter(spec,model_key,system,campaign=HERE):
    if system=='base':return None
    if system not in study.SYSTEMS:raise ValueError('Unknown system')
    campaign=source_campaign(system)
    seed=system[5:];job=spec['training_jobs'][seed]
    root=Path(campaign)/'reports'/f'full_{model_key}_seed{seed}_j{job}'
    completion=root/'completion.json'
    if not completion.is_file():raise ValueError(f'Registered {model_key} {system} training has not completed')
    done=read(completion)
    if done.get('status')!='complete' or done.get('training_rounds')!=50 or done.get('final_step')!=51 or not done.get('step50_matches_final'):
        raise ValueError('Not a completed uninterrupted 50-round trajectory')
    saved=done['checkpoints'][str(CHECKPOINT_STEP)]
    if saved.get('trajectory_step')!=CHECKPOINT_STEP:raise ValueError('Wrong paired checkpoint step')
    adapter=Path(saved['path']).resolve()
    if adapter.name!=f'step_{CHECKPOINT_STEP:05d}':raise ValueError('Wrong paired checkpoint directory')
    if not adapter.is_relative_to(root.resolve()):raise ValueError('Adapter outside registered run')
    if system in ('seed_42','seed_43','seed_44'):
        # Original weights were deliberately deleted after completed evaluations.
        # Only frozen archived outputs may use this receipt-based lineage check.
        validate()
        receipt=read(result_dir(system)/'manifest.json')['checkpoint']
        if (receipt['path']!=str(adapter) or receipt['sha256']!=saved['sha256']
                or str(receipt['training_job'])!=str(job)
                or receipt['seed']!=int(seed)
                or receipt['trajectory_step']!=CHECKPOINT_STEP
                or receipt['completion']!=artifact(completion)):
            raise ValueError('Archived checkpoint receipt mismatch')
        if study.sha(root/'base_manifest.json')!=spec['base']['sha256']:
            raise ValueError('Archived base receipt mismatch')
        if study.sha(root/'dataset_manifest.json')!=study.sha(HERE.parent/'data/exp3b_registered/manifest.json'):
            raise ValueError('Archived training dataset mismatch')
        return receipt
    if study.sha(adapter/'adapter_model.safetensors')!=saved['sha256']:raise ValueError('Adapter weight hash mismatch')
    if read(adapter/'adapter_config.json').get('r')!=32:raise ValueError('Unexpected adapter rank')
    if study.sha(root/'base_manifest.json')!=spec['base']['sha256']:raise ValueError('Training used a different base')
    data=Path(campaign).parent/'data/exp3b_registered/manifest.json'
    if study.sha(root/'dataset_manifest.json')!=study.sha(data):raise ValueError('Training data manifest changed')
    return dict(path=str(adapter),sha256=saved['sha256'],training_job=job,seed=int(seed),
        completion=artifact(completion),trajectory_step=CHECKPOINT_STEP,training_rounds=CHECKPOINT_STEP,
        run_training_rounds=50,evaluation_step=CHECKPOINT_STEP,lineage='fresh_uninterrupted_50')


def run_unit(directory,model_key,system,out,dry_run=False):
    if system not in ('seed_45','seed_46'):raise ValueError('Reuse archived systems; only new seeds may run inference')
    plan,m=load(directory);spec=m['roster'][model_key]
    base=read(spec['base']['path']);adapter=resolve_adapter(spec,model_key,system)
    print(json.dumps(dict(stage='verify_base',model=model_key,system=system)),flush=True)
    model,hashes=local_model_files(base['snapshot'])
    if any(hashes.get(k)!=v for k,v in base['files_sha256'].items()):raise ValueError('Base snapshot differs from pinned weights')
    if adapter:
        config=read(model/'config.json');saved=read(Path(adapter['path'])/'config.json')
        for field in ('model_type','vocab_size','hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','num_key_value_heads'):
            if config.get(field)!=saved.get(field):raise ValueError('Adapter/base architecture mismatch')
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
    prompts=[format_prompt(tokenizer,r['prompt'],spec['template']) for r in plan]
    lengths=[len(tokenizer.encode(p,add_special_tokens=False)) for p in prompts]
    if max(lengths)+study.DECODING['max_tokens']>EXECUTION['max_model_len']:raise ValueError('Prompt requires truncation')
    rendered=[study.text_sha(p) for p in prompts]
    if dry_run:
        print(json.dumps(dict(status='preflight_pass',model=model_key,system=system,n_prompts=len(plan),n_forecasts=len(plan)*5,max_prompt_tokens=max(lengths))))
        return
    import torch
    gpu=torch.cuda.get_device_name(0)
    if gpu!=EXECUTION['gpu_name']:raise ValueError('Unexpected inference GPU: '+gpu)
    meta=dict(protocol_version=VERSION,model_key=model_key,system=system,
        plan_manifest_sha256=study.sha(Path(directory)/'manifest.json'),plan_sha256=m['plan_sha256'],
        model_id=spec['model_id'],model_snapshot=str(model),base_manifest_sha256=spec['base']['sha256'],base_file_hashes=hashes,
        checkpoint=adapter,decoding=m['decoding'],execution=EXECUTION,gpu_name=gpu,
        package_versions={k:importlib.metadata.version(k) for k in ['torch','transformers','vllm']},
        rendered_prompt_hashes=rendered,max_prompt_tokens=max(lengths),n_markets=m['n_markets'],
        n_planned_branches=len(plan),n_planned_draws=len(plan)*5)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    metadata=out/'manifest.json'
    if metadata.exists():
        if read(metadata)!=meta:raise ValueError('Incompatible per-system resume')
    else:study.write_new(metadata,meta)
    raw=out/'responses.jsonl';records=study.read_jsonl(raw) if raw.exists() else []
    seen=validate_records(records,plan,system,rendered)
    if (out/'completion.json').exists():
        done=read(out/'completion.json')
        if len(seen)!=len(plan) or done['responses_sha256']!=study.sha(raw) or done['manifest_sha256']!=study.sha(metadata):raise ValueError('Invalid completion record')
        print('System already complete; no inference repeated.');return
    lock=out/'writer.lock';study.write_new(lock,dict(pid=os.getpid(),job_id=os.environ.get('SLURM_JOB_ID'),started_at=now()))
    try:
        study.write_new(out/f'execution_{os.environ.get("SLURM_JOB_ID",os.getpid())}.json',dict(started_at=now(),gpu_name=gpu,job_id=os.environ.get('SLURM_JOB_ID')))
        if len(seen)<len(plan):
            import vllm
            from vllm.lora.request import LoRARequest
            settings={k:v for k,v in EXECUTION.items() if k not in ('batch_size','gpu_name')}
            llm=vllm.LLM(model=str(model),tokenizer=str(model),enable_lora=True,max_lora_rank=32,trust_remote_code=True,**settings)
            sampling=vllm.SamplingParams(**study.DECODING)
            request=None if adapter is None else LoRARequest('fixed_history_'+system,int(system[5:])-41,adapter['path'])
            pending=[i for i,r in enumerate(plan) if (r['task_id'],r['branch']) not in seen]
            for offset in range(0,len(pending),EXECUTION['batch_size']):
                indices=pending[offset:offset+EXECUTION['batch_size']]
                values,draws,responses=generate_draws(llm,[prompts[i] for i in indices],sampling,request)
                with raw.open('a') as f:
                    for j,i in enumerate(indices):
                        r=plan[i];record=dict(system=system,task_id=r['task_id'],branch=r['branch'],prompt_sha256=r['prompt_sha256'],
                            rendered_prompt_sha256=rendered[i],probability=values[j],draws=draws[j],responses=responses[j])
                        f.write(json.dumps(record,sort_keys=True)+'\n')
                    f.flush();os.fsync(f.fileno())
                print(json.dumps(dict(model=model_key,system=system,completed=len(seen)+min(offset+len(indices),len(pending)),planned=len(plan))),flush=True)
        complete=study.read_jsonl(raw)
        if len(validate_records(complete,plan,system,rendered))!=len(plan):raise ValueError('Incomplete output roster')
        study.write_new(out/'completion.json',dict(status='complete',completed_at=now(),responses_sha256=study.sha(raw),
            manifest_sha256=study.sha(metadata),n_branches=len(plan),n_draws=len(plan)*5))
    finally:lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['validate','run'])
    p.add_argument('--system',choices=list(study.SYSTEMS));a=p.parse_args()
    if a.command=='validate':validate();print('Registered inputs verified')
    else:run_unit(HERE,MODEL_KEY,a.system,result_dir(a.system))
