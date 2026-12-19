"""Freeze one design, bind and forecast each ready system independently."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path

import study
from run import local_model_files
from evaluate_scale_holdout import format_prompt, generate_draws, aggregate_draws

HERE=Path(__file__).resolve().parent
CAMPAIGN=HERE.parent/'reproduction_20261106'
VERSION='exp4_fixed_history_v3_incremental_execution'
EXECUTION=dict(batch_size=8,max_model_len=4096,max_num_seqs=32,
    max_num_batched_tokens=4096,dtype='bfloat16',tensor_parallel_size=1,
    gpu_memory_utilization=.90,enforce_eager=True,gpu_name='NVIDIA RTX A5000')


def read(path):return json.loads(Path(path).read_text())
def now():return datetime.now(timezone.utc).isoformat()


def artifact(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=study.sha(path))


def freeze(release,out):
    release,out=Path(release).resolve(),Path(out).resolve()
    material=read(release/'materials_manifest.json')
    for name,key in [('reviewed_packets.jsonl','packets_sha256'),('plan_preview.jsonl','plan_preview_sha256'),('exclusions.json','exclusions_sha256')]:
        if study.sha(release/name)!=material[key]:raise ValueError('Material release changed')
    if (study.sha(HERE/'study.py')!=material['compiler_sha256']
            or study.sha(HERE/'PROTOCOL.md')!=material['protocol_sha256']):
        raise ValueError('Scientific material compiler/protocol changed')
    rows,source=study.validate_holdout()
    eligible=study.eligible_rows(rows,read(release/'exclusions.json'))
    plan=study.make_plan(eligible,study.read_jsonl(release/'reviewed_packets.jsonl'))
    if plan!=study.read_jsonl(release/'plan_preview.jsonl'):raise ValueError('Release plan differs from exact contexts')
    ledger=read(CAMPAIGN/'manifests/submission.json')
    roster={}
    for key in study.REPORTS:
        base_path=CAMPAIGN/'manifests'/f'{key}_base.json';base=read(base_path)
        entries=[j for j in ledger['jobs'] if j['model']==key and j['stage']=='full']
        if sorted(j['seed'] for j in entries)!=list(study.SEEDS):raise ValueError('Training roster changed')
        roster[key]=dict(model_id=base['model_id'],template=study.TEMPLATES[key],base=artifact(base_path),
            training_jobs={str(j['seed']):j['job_id'] for j in entries})
    paths=[HERE/'incremental.py',HERE/'study.py',HERE/'run.py',HERE/'analyze.py',HERE/'INCREMENTAL_PROTOCOL.md',
        HERE/'PROTOCOL.md',CAMPAIGN/'manifests/submission.json',CAMPAIGN.parent/'data/exp3b_registered/manifest.json',
        release/'materials_manifest.json',release/'reviewed_packets.jsonl',release/'exclusions.json',
        HERE.parent/'scripts/evaluate_scale_holdout.py',HERE.parent/'scripts/evaluate_locked_test.py',HERE.parent/'scripts/family_clusters.py']
    frozen=[artifact(p) for p in paths]
    frozen.extend(spec['base'] for spec in roster.values())
    manifest=dict(protocol_version=VERSION,status='frozen',created_at=now(),scientific_protocol=study.FILTERED_VERSION,
        checkpoint_lineage='reproduction_20261106',release=str(release),roster=roster,
        systems=list(study.SYSTEMS),branches=list(study.BRANCHES),decoding=study.DECODING,execution=EXECUTION,
        n_source_markets=len(rows),n_excluded=len(rows)-len(eligible),n_markets=len(eligible),n_prompts=len(plan),
        n_families=len(study.connected_index_groups(eligible)),planned_forecasts=len(plan)*12*5,
        holdout_sha256=source['hashes']['test_tasks_sha256'],frozen_artifacts=frozen)
    if out.exists():raise FileExistsError('Freeze output already exists')
    out.mkdir(parents=True)
    study.write_new(out/'plan.jsonl',plan,lines=True)
    manifest['plan_sha256']=study.sha(out/'plan.jsonl')
    study.write_new(out/'manifest.json',manifest)
    print(json.dumps(dict(status='frozen',n_markets=len(eligible),n_prompts=len(plan),planned_forecasts=manifest['planned_forecasts'])))


def load(directory):
    directory=Path(directory);m=read(directory/'manifest.json')
    if m.get('protocol_version')!=VERSION or m.get('status')!='frozen':raise ValueError('Not an incremental freeze')
    for item in m['frozen_artifacts']:
        if study.sha(item['path'])!=item['sha256']:raise ValueError('Frozen artifact changed: '+item['path'])
    if study.sha(directory/'plan.jsonl')!=m['plan_sha256']:raise ValueError('Frozen prompts changed')
    if m['execution']!=EXECUTION or m['decoding']!=study.DECODING or m['systems']!=list(study.SYSTEMS) or m['branches']!=list(study.BRANCHES):
        raise ValueError('Execution roster or decoding changed')
    if set(m['roster'])!=set(study.REPORTS):raise ValueError('Model roster changed')
    rows,source=study.validate_holdout();release=Path(m['release'])
    eligible=study.eligible_rows(rows,read(release/'exclusions.json'))
    plan=study.read_jsonl(directory/'plan.jsonl')
    if (source['hashes']['test_tasks_sha256']!=m['holdout_sha256']
            or plan!=study.make_plan(eligible,study.read_jsonl(release/'reviewed_packets.jsonl'))
            or m['n_markets']!=len(eligible) or m['n_source_markets']!=len(rows)
            or m['n_excluded']!=len(rows)-len(eligible) or m['n_prompts']!=len(plan)
            or m['planned_forecasts']!=len(plan)*12*5):raise ValueError('Frozen plan or denominator mismatch')
    return plan,m


def resolve_adapter(spec,model_key,system,campaign=CAMPAIGN):
    if system=='base':return None
    if system not in study.SYSTEMS:raise ValueError('Unknown system')
    seed=system[5:];job=spec['training_jobs'][seed]
    root=Path(campaign)/'reports'/f'full_{model_key}_seed{seed}_j{job}'
    completion=root/'completion.json'
    if not completion.is_file():raise ValueError(f'Registered {model_key} {system} training has not completed')
    done=read(completion);adapter=Path(done['final_adapter']).resolve()
    if done.get('status')!='complete' or done.get('final_step')!=301 or not adapter.is_relative_to(root.resolve()):
        raise ValueError('Not the registered final adapter')
    weights=adapter/'adapter_model.safetensors'
    if study.sha(weights)!=done['adapter_sha256']:raise ValueError('Adapter weight hash mismatch')
    if read(adapter/'adapter_config.json').get('r')!=32:raise ValueError('Unexpected adapter rank')
    if study.sha(root/'base_manifest.json')!=spec['base']['sha256']:raise ValueError('Training used a different base')
    data=Path(campaign).parent/'data/exp3b_registered/manifest.json'
    if study.sha(root/'dataset_manifest.json')!=study.sha(data):raise ValueError('Training data manifest changed')
    return dict(path=str(adapter),sha256=done['adapter_sha256'],training_job=job,seed=int(seed),
        completion=artifact(completion),final_step=301)


def validate_records(records,plan,system,rendered_hashes=None):
    expected={(r['task_id'],r['branch']):(i,r) for i,r in enumerate(plan)};seen=set()
    for row in records:
        key=(row['task_id'],row['branch'])
        if key not in expected or key in seen or row['system']!=system:raise ValueError('Duplicate or unplanned forecast')
        i,planned=expected[key]
        if row['prompt_sha256']!=planned['prompt_sha256']:raise ValueError('Forecast prompt changed')
        if rendered_hashes is not None and row['rendered_prompt_sha256']!=rendered_hashes[i]:raise ValueError('Rendered prompt changed')
        if len(row['draws'])!=5 or len(row['responses'])!=5:raise ValueError('Missing raw draws')
        for value in row['draws']:
            if value is not None and (type(value) not in (int,float) or not 0<=value<=1):raise ValueError('Invalid probability')
        if aggregate_draws(row['draws'])!=row['probability']:raise ValueError('Aggregate differs from draws')
        seen.add(key)
    return seen


def run_unit(directory,model_key,system,out,dry_run=False):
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


def analyze_all(directory,results,out):
    plan,m=load(directory);records={};sources={};missing=[]
    for key,spec in m['roster'].items():
        records[key]=[];sources[key]={}
        for system in study.SYSTEMS:
            root=Path(results)/key/system
            if not (root/'completion.json').exists():missing.append(key+'/'+system);continue
            meta=read(root/'manifest.json');done=read(root/'completion.json')
            if (meta['model_key']!=key or meta['system']!=system or meta['plan_manifest_sha256']!=study.sha(Path(directory)/'manifest.json')
                    or meta['decoding']!=study.DECODING or meta['execution']!=EXECUTION
                    or meta['checkpoint']!=resolve_adapter(spec,key,system)
                    or meta['base_manifest_sha256']!=spec['base']['sha256']):raise ValueError('System provenance mismatch')
            if done['responses_sha256']!=study.sha(root/'responses.jsonl') or done['manifest_sha256']!=study.sha(root/'manifest.json'):raise ValueError('Completed outputs changed')
            rows=study.read_jsonl(root/'responses.jsonl')
            if len(validate_records(rows,plan,system,meta['rendered_prompt_hashes']))!=len(plan):raise ValueError('Incomplete system coverage')
            records[key].extend(rows);sources[key][system]=artifact(root/'completion.json')
    if missing:raise ValueError('Final comparison requires all planned systems: '+', '.join(missing))
    import analyze
    result=analyze.analyze(plan,records)
    result.update(protocol_version=VERSION,scientific_protocol=m['scientific_protocol'],checkpoint_lineage=m['checkpoint_lineage'],
        n_source_markets=m['n_source_markets'],n_excluded=m['n_excluded'],sources=sources,
        plan_manifest_sha256=study.sha(Path(directory)/'manifest.json'),status='complete')
    study.write_new(out,result)
    print(json.dumps(dict(status='complete',n_markets=result['n_markets'],n_systems=12)))


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('freeze');p.add_argument('--release',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p=sub.add_parser('run');p.add_argument('--plan',type=Path,required=True);p.add_argument('--model-key',choices=list(study.REPORTS),required=True)
    p.add_argument('--system',choices=list(study.SYSTEMS),required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--dry-run',action='store_true')
    p=sub.add_parser('analyze');p.add_argument('--plan',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='freeze':freeze(args.release,args.out)
    elif args.command=='run':run_unit(args.plan,args.model_key,args.system,args.out,args.dry_run)
    else:analyze_all(args.plan,args.results,args.out)


if __name__=='__main__':main()
