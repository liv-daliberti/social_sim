"""Paired factual-news evaluation and descriptive Brier analysis."""
import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def dt(s): return datetime.fromisoformat(s.replace('Z','+00:00'))

def validate_rows(rows):
    assert len({r['task_id'] for r in rows})==len(rows)
    for r in rows:
        assert dt(r['cutoff'])<dt(r['publication'])<=dt(r['forecast'])<dt(r['close'])
        assert all(dt(p['ts'])<dt(r['cutoff']) for p in r['price_history'])
        assert r['y'] in (0,1)
        assert r['no_news'].split('Additional information:')[0]==r['with_news'].split('Additional information:')[0]

def verify():
    m=json.loads((HERE/'manifest.json').read_text())
    for path,h in m['files'].items(): assert sha(HERE/path)==h,path
    for path,h in m['helpers'].items(): assert sha(path)==h,path
    rows=json.loads((HERE/'tasks.json').read_text());validate_rows(rows)
    assert len(rows)==m['tasks']
    return m,rows

def loss(p,y):
    if p is None: return 1.0
    assert math.isfinite(p) and 0<=p<=1
    return (p-y)**2

def run(size):
    m,rows=verify(); spec=m['models'][size]
    target=HERE/f'results_{size}.json'
    assert not target.exists(), 'Refuse to overwrite predictions'
    a=Path(spec['adapter'])
    assert sha(a/'adapter_model.safetensors')==spec['adapter_sha']
    assert sha(a/'adapter_config.json')==spec['adapter_config_sha']
    base=json.loads((HERE/spec['base_manifest']).read_text());snapshot=Path(base['snapshot'])
    for path,h in base['files_sha256'].items(): assert sha(snapshot/path)==h,path
    sys.path.insert(0,str(ROOT/'scripts'))
    from evaluate_scale_holdout import format_prompt,generate_draws
    import vllm
    from vllm.lora.request import LoRARequest
    llm=vllm.LLM(model=str(snapshot),enable_lora=True,max_lora_rank=32,max_model_len=4096,
                 max_num_seqs=16,gpu_memory_utilization=.90,tensor_parallel_size=1,dtype='bfloat16',trust_remote_code=True)
    tokenizer=llm.get_tokenizer()
    output=dict(model=size,manifest_sha=sha(HERE/'manifest.json'),job_id=os.environ.get('SLURM_JOB_ID'),systems={})
    for system,adapter in [('base',None),('round50_seed42',LoRARequest('pilot_seed42',1,str(a)))]:
        output['systems'][system]={}
        for arm in ['no_news','with_news']:
            prompts=[format_prompt(tokenizer,r[arm],spec['template']) for r in rows]
            assert max(len(tokenizer.encode(p)) for p in prompts)+m['max_tokens']<=4096
            sampling=vllm.SamplingParams(n=m['draws'],temperature=m['temperature'],top_p=m['top_p'],
                top_k=m['top_k'],max_tokens=m['max_tokens'],seed=m['sampling_seed'])
            values,draws,texts=generate_draws(llm,prompts,sampling,adapter)
            output['systems'][system][arm]=dict(values=values,draws=draws,responses=texts,
                task_ids=[r['task_id'] for r in rows],prompt_sha=[hashlib.sha256(p.encode()).hexdigest() for p in prompts])
            (HERE/f'partial_{size}.json').write_text(json.dumps(output,indent=2)+'\n')
    target.write_text(json.dumps(output,indent=2)+'\n')
    print('Completed',size)

def analyze():
    m,rows=verify();out=dict(manifest_sha=sha(HERE/'manifest.json'),limitations=m['limitations'],models={})
    for size in m['models']:
        d=json.loads((HERE/f'results_{size}.json').read_text());assert d['manifest_sha']==out['manifest_sha']
        result={}
        for system in ['base','round50_seed42']:
            s=d['systems'][system]; losses={}
            for arm in ['no_news','with_news']:
                assert s[arm]['task_ids']==[r['task_id'] for r in rows]
                assert len(s[arm]['values'])==len(rows)
                losses[arm]=[loss(p,r['y']) for p,r in zip(s[arm]['values'],rows)]
            v=[a-b for a,b in zip(losses['no_news'],losses['with_news'])]
            packets={k:mean(v[i] for i,r in enumerate(rows) if r['packet']==k) for k in sorted({r['packet'] for r in rows})}
            result[system]=dict(brier_no_news=mean(losses['no_news']),brier_with_news=mean(losses['with_news']),
                value_of_news=mean(v),packet_values=packets,equal_packet_value=mean(packets.values()),
                invalid_tasks={arm:sum(p is None for p in s[arm]['values']) for arm in s},
                per_market=[dict(task_id=r['task_id'],question=r['question'],packet=r['packet'],y=r['y'],
                    no_news=s['no_news']['values'][i],with_news=s['with_news']['values'][i],value_of_news=v[i]) for i,r in enumerate(rows)])
        result['training_change_in_news_value']=result['round50_seed42']['value_of_news']-result['base']['value_of_news']
        result['training_change_equal_packet']=result['round50_seed42']['equal_packet_value']-result['base']['equal_packet_value']
        out['models'][size]=result
    (HERE/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
    lines=['# Factual-news pilot','', 'Positive value means news reduced Brier error. Brier uses the mean of five draws; any invalid draw penalizes the task with loss 1.','',
           '| Model | Checkpoint | No news | With news | Value of news | Equal-packet value |','|---|---|---:|---:|---:|---:|']
    for size,result in out['models'].items():
        for system in ['base','round50_seed42']:
            r=result[system];lines.append(f"| {size} | {system} | {r['brier_no_news']:.6f} | {r['brier_with_news']:.6f} | {r['value_of_news']:+.6f} | {r['equal_packet_value']:+.6f} |")
        lines.extend(['',f"{size}: training change in news value {result['training_change_in_news_value']:+.6f}; equal-packet change {result['training_change_equal_packet']:+.6f}.",''])
    lines+=['','Exploratory only: nine markets, three shared news events, one training seed per model. No population claim or significance test. Source editions retrieved retrospectively; historical revision risk is not eliminated. See analysis.json for every market and packet.']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['verify','run','analyze']);p.add_argument('--model',choices=['4b','8b']);a=p.parse_args()
    if a.command=='verify':verify();print('PASS: frozen hashes, paired histories, temporal boundaries, complete task roster')
    elif a.command=='run':run(a.model)
    else:analyze()
