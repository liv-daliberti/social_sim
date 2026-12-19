"""Evaluate new replication adapters beside the frozen original Exp4 results."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
POLY=HERE.parent
sys.path.insert(0,str(POLY/'scripts'))
import evaluate_locked_test as original
import evaluate_scale_holdout as scale

TEMPLATES={'qwen3_4b':'biased_news','qwen3_8b':'auto_no_think','llama3_1_8b':'auto'}
ENDPOINT_REPORTS={'qwen3_4b':'exp3b_locked_test_j30505540.summary.json',
 'qwen3_8b':'exp3b_qwen3_8b_locked_test_j30856250.summary.json',
 'llama3_1_8b':'exp3b_llama3_1_8b_locked_test_j30856254.summary.json'}
SCALE_REPORTS={'qwen3_4b':'exp4_scale_qwen3_4b_stochastic_j30870546.summary.json',
 'qwen3_8b':'exp4_scale_qwen3_8b_stochastic_j30870547.summary.json',
 'llama3_1_8b':'exp4_scale_llama3_1_8b_stochastic_j30889436.summary.json'}


def collect_adapters(key):
    ledger=json.loads((HERE/'manifests/submission.json').read_text())
    entries=[j for j in ledger['jobs'] if j['model']==key and j['stage']=='full']
    assert sorted(j['seed'] for j in entries)==[42,43,44]
    adapters={}
    for j in entries:
        root=HERE/'reports'/f"full_{key}_seed{j['seed']}_j{j['job_id']}"
        done=json.loads((root/'completion.json').read_text())
        p=Path(done['final_adapter'])
        assert done['status']=='complete' and done['final_step']==301
        assert p.is_relative_to(root) and scale.sha256(p/'adapter_model.safetensors')==done['adapter_sha256']
        assert scale.sha256(root/'dataset_manifest.json')==scale.sha256(POLY/'data/exp3b_registered/manifest.json')
        adapters[str(j['seed'])]=dict(path=str(p),sha256=done['adapter_sha256'],training_job=j['job_id'])
    return adapters


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-key',choices=list(TEMPLATES),required=True)
    args=parser.parse_args()
    key=args.model_key;adapters=collect_adapters(key)
    base=json.loads((HERE/'manifests'/f'{key}_base.json').read_text())
    out=HERE/'reports'/f'evaluation_{key}'
    out.mkdir(parents=True,exist_ok=True)
    if list(out.glob('*.jsonl')):raise RuntimeError('Evaluation output exists; preserve before an explicit recovery run')
    import vllm
    from vllm.lora.request import LoRARequest
    llm=vllm.LLM(model=base['snapshot'],enable_lora=True,max_lora_rank=32,
        max_model_len=1920,gpu_memory_utilization=.90,trust_remote_code=True,enforce_eager=True)
    baseline=json.loads((POLY/'reports/exp3b_baselines.json').read_text())
    for cohort,n,temp,parent in [('test1024',1,0,ENDPOINT_REPORTS[key]),('scale318',5,.7,SCALE_REPORTS[key])]:
        rows=original.read_jsonl(POLY/'data/exp3b_registered/test.tasks.jsonl') if n==1 else scale.validate_holdout()[0]
        prompts=[scale.format_prompt(llm.get_tokenizer(),r['input'],TEMPLATES[key]) for r in rows]
        sampling=vllm.SamplingParams(temperature=temp,max_tokens=128) if n==1 else vllm.SamplingParams(n=5,temperature=.7,top_p=.8,top_k=20,seed=scale.SAMPLING_SEED,max_tokens=128)
        predictions={};responses={};draws={}
        for i,name in enumerate(['base','seed_42','seed_43','seed_44']):
            request=None if name=='base' else LoRARequest(f'exp4rep_{name}',i,adapters[name[5:]]['path'])
            if n==1:
                predictions[name],responses[name]=original.generate(llm,prompts,sampling,request)
            else:
                predictions[name],draws[name],responses[name]=scale.generate_draws(llm,prompts,sampling,request)
        models={name:original.summarize(values,rows) for name,values in predictions.items()}
        labels=[bool(r['settlement_yes']) for r in rows]
        losses={name:[original.losses(p,y)[0] for p,y in zip(values,labels)] for name,values in predictions.items()}
        trained=[sum(losses[s][i] for s in ['seed_42','seed_43','seed_44'])/3 for i in range(len(rows))]
        market=[float(r['market_yes_prob']) for r in rows]
        params=baseline['platt_parameters']
        platt=[original.sigmoid(float(params['intercept'])+float(params['market_logit_slope'])*original.logit(p)) for p in market]
        frozen=json.loads((POLY/'reports'/parent).read_text())
        result=dict(protocol_version='exp4_reproduction_20261106',cohort=cohort,model_key=key,
            base_manifest=base,adapters=adapters,models=models,
            baselines={'market':original.summarize(market,rows),'platt':original.summarize(platt,rows)},
            trained_mean_brier=sum(trained)/len(rows),
            comparisons={'trained_minus_base':original.cluster_bootstrap_delta(rows,trained,losses['base']),
              'trained_minus_market':original.cluster_bootstrap_delta(rows,trained,[original.losses(p,y)[0] for p,y in zip(market,labels)]),
              'trained_minus_platt':original.cluster_bootstrap_delta(rows,trained,[original.losses(p,y)[0] for p,y in zip(platt,labels)])},
            original_report=str(POLY/'reports'/parent),original_models=frozen['models'],
            original_report_sha256=scale.sha256(POLY/'reports'/parent),
            interpretation='New A100 replication on previously evaluated holdouts; original results are retained unchanged.')
        with (out/f'{cohort}.jsonl').open('x') as f:
            for i,row in enumerate(rows):
                f.write(json.dumps(dict(task_id=row['task_id'],predictions={k:v[i] for k,v in predictions.items()},
                    responses={k:v[i] for k,v in responses.items()},draws={k:v[i] for k,v in draws.items()}))+'\n')
        (out/f'{cohort}.summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(model_key=key,cohort=cohort,trained_mean_brier=result['trained_mean_brier'])),flush=True)


if __name__=='__main__':main()
