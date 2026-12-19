"""Evaluate one frozen system on both historical cohorts, retaining every draw."""
import argparse
import json
import os
from pathlib import Path
import extension as ext
from config import TEMPLATE
import evaluate_locked_test as endpoint
import evaluate_scale_holdout as scale


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--system',choices=['base','seed_42','seed_43','seed_44'],required=True)
    args=parser.parse_args();system=args.system
    _,m=ext.load(ext.HERE);spec=m['roster'][ext.MODEL_KEY]
    base=ext.read(spec['base']['path']);adapter=ext.resolve_adapter(spec,ext.MODEL_KEY,system)
    parent=ext.HERE/'results'/system
    news=ext.read(parent/'completion.json');news_meta=ext.read(parent/'manifest.json')
    if news['status']!='complete' or news_meta['checkpoint']!=adapter:
        raise ValueError('Historical evaluation requires this system\'s completed updating run')
    if news['manifest_sha256']!=ext.study.sha(parent/'manifest.json'):
        raise ValueError('Updating manifest changed')
    out=parent/'historical';out.mkdir(parents=True,exist_ok=True)
    metadata=dict(protocol_version=ext.VERSION,system=system,checkpoint=adapter,
        registration_sha256=ext.study.sha(ext.HERE/'registration.json'),
        base_manifest_sha256=spec['base']['sha256'],execution=ext.EXECUTION,
        cohorts={'test1024':dict(n=1,temperature=0,max_tokens=128),
                 'scale318':dict(n=5,temperature=.7,top_p=.8,top_k=20,seed=scale.SAMPLING_SEED,max_tokens=128)})
    if (out/'manifest.json').exists():
        if ext.read(out/'manifest.json')!=metadata:raise ValueError('Historical manifest changed')
    else:ext.study.write_new(out/'manifest.json',metadata)
    if (out/'completion.json').exists():
        done=ext.read(out/'completion.json')
        for name,h in done['files_sha256'].items():
            if ext.study.sha(out/name)!=h:raise ValueError('Completed historical output changed')
        print('Historical evaluation already complete');return
    if list(out.glob('execution_*.json')) and not (out/'recovery.json').exists():
        raise ValueError('Interrupted historical run requires a documented recovery.json before resuming saved rows')
    lock=out/'writer.lock';ext.study.write_new(lock,dict(job_id=os.environ.get('SLURM_JOB_ID'),started_at=ext.now()))
    try:
        ext.study.write_new(out/f'execution_{os.environ.get("SLURM_JOB_ID",os.getpid())}.json',dict(started_at=ext.now()))
        import torch
        if torch.cuda.get_device_name(0)!=ext.EXECUTION['gpu_name']:raise ValueError('Wrong inference hardware')
        import vllm
        from vllm.lora.request import LoRARequest
        settings={k:v for k,v in ext.EXECUTION.items() if k not in ('batch_size','gpu_name')}
        llm=vllm.LLM(model=base['snapshot'],tokenizer=base['snapshot'],enable_lora=True,max_lora_rank=32,**settings)
        request=None if adapter is None else LoRARequest(system,1,adapter['path'])
        for cohort,rows in [('test1024',endpoint.read_jsonl(ext.HERE.parent/'data/exp3b_registered/test.tasks.jsonl')),
                            ('scale318',scale.validate_holdout()[0])]:
            prompts=[scale.format_prompt(llm.get_tokenizer(),r['input'],TEMPLATE) for r in rows]
            if max(len(llm.get_tokenizer().encode(p,add_special_tokens=False)) for p in prompts)+128>ext.EXECUTION['max_model_len']:
                raise ValueError('Historical prompt requires truncation')
            path=out/(cohort+'.jsonl');saved=ext.study.read_jsonl(path) if path.exists() else []
            expected={r['task_id']:ext.study.text_sha(p) for r,p in zip(rows,prompts)}
            seen=set();sampling=vllm.SamplingParams(**metadata['cohorts'][cohort])
            for r in saved:
                if r['task_id'] in seen or r['prompt_sha256']!=expected.get(r['task_id']) or len(r['responses'])!=metadata['cohorts'][cohort]['n']:
                    raise ValueError('Invalid saved historical roster')
                seen.add(r['task_id'])
            pending=[i for i,r in enumerate(rows) if r['task_id'] not in seen]
            for offset in range(0,len(pending),8):
                ids=pending[offset:offset+8]
                if cohort=='test1024':
                    values,responses=endpoint.generate(llm,[prompts[i] for i in ids],sampling,request)
                    draws=[[v] for v in values];responses=[[r] for r in responses]
                else:values,draws,responses=scale.generate_draws(llm,[prompts[i] for i in ids],sampling,request)
                with path.open('a') as f:
                    for j,i in enumerate(ids):
                        f.write(json.dumps(dict(task_id=rows[i]['task_id'],prompt_sha256=expected[rows[i]['task_id']],
                            probability=values[j],draws=draws[j],responses=responses[j]))+'\n')
                    f.flush();os.fsync(f.fileno())
                print(json.dumps(dict(cohort=cohort,system=system,completed=len(seen)+offset+len(ids),planned=len(rows))),flush=True)
            records=ext.study.read_jsonl(path)
            if len(records)!=len(rows) or {r['task_id'] for r in records}!=set(expected):raise ValueError('Incomplete historical roster')
        files={name:ext.study.sha(out/name) for name in ['manifest.json','test1024.jsonl','scale318.jsonl']}
        ext.study.write_new(out/'completion.json',dict(status='complete',files_sha256=files,completed_at=ext.now()))
    finally:lock.unlink()


if __name__=='__main__':main()
