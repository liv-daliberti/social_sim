"""Validate frozen datasets, tokenization, and restoration before training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from importlib.metadata import version

HERE=Path(__file__).resolve().parent
POLY=HERE.parent
REPO=HERE.parents[2]
sys.path.insert(0,str(POLY/'scripts'))
sys.path.insert(0,str(POLY/'fixed_history'))
from launch_model_extension import validate_frozen_inputs

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model-key',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    validate_frozen_inputs()
    manifest=json.loads((HERE/'base_manifest.json').read_text())
    snapshot=Path(manifest['snapshot'])
    from transformers import AutoTokenizer
    from datasets import load_from_disk
    tokenizer=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True)
    for filename in ['config.json','tokenizer.json','tokenizer_config.json']:
        assert digest(snapshot/filename)==manifest['files_sha256'][filename]
    schedule=load_from_disk(str(POLY/'data/exp3b_registered/hf_train_schedule'))
    dev=load_from_disk(str(POLY/'data/exp3b_registered/hf_dev'))
    if hasattr(schedule,'keys') and 'train' in schedule:schedule=schedule['train']
    if hasattr(dev,'keys') and 'train' in dev:dev=dev['train']
    assert len(schedule)==4800,len(schedule)
    assert len(dev)==512,len(dev)
    data=POLY/'data/exp3b_registered'
    frozen=json.loads((data/'manifest.json').read_text())
    train_rows=[json.loads(s) for s in (data/'train.tasks.jsonl').read_text().splitlines() if s]
    dev_rows=[json.loads(s) for s in (data/'dev.tasks.jsonl').read_text().splitlines() if s]
    train_pairs={(r['input'],r['reference']) for r in train_rows}
    assert all((r['input'],r['reference']) in train_pairs for r in schedule)
    assert list(dev['input'])==[r['input'] for r in dev_rows]
    assert list(dev['reference'])==[r['reference'] for r in dev_rows]
    ids=[json.loads(r['reference'])['task_id'] for r in schedule]
    order_hash=hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    assert order_hash==frozen['training_schedule']['task_order_sha256']
    from evaluate_scale_holdout import format_prompt
    assert args.model_key=='qwen25_72b'
    template='auto'
    config=json.loads((snapshot/'config.json').read_text())
    assert config['model_type']=='qwen2',config['model_type']
    assert config['num_attention_heads']%8==0
    assert config['num_key_value_heads']%8==0
    lengths=[len(tokenizer.encode(format_prompt(tokenizer,r['input'],template),add_special_tokens=False)) for dataset in [schedule,dev] for r in dataset]
    assert max(lengths)<=1792,max(lengths)
    # Check the full frozen evaluation roster before allocating training GPUs.
    import study
    import evaluate_scale_holdout as scale
    plan=study.read_jsonl(HERE/'plan.jsonl')
    test_rows=study.read_jsonl(data/'test.tasks.jsonl')
    holdout,_=scale.validate_holdout()
    eval_texts=[r['prompt'] for r in plan]+[r['input'] for r in test_rows+holdout]
    eval_lengths=[len(tokenizer.encode(format_prompt(tokenizer,t,template),add_special_tokens=False)) for t in eval_texts]
    assert max(eval_lengths)+128<=1920,max(eval_lengths)
    sources=[Path(__file__),REPO/'.runtime/oat/oat/learners/base.py',
        REPO/'.runtime/oat/oat/algorithms/ppo.py',
        REPO/'exp3_training_transfer/biased_news/run_biased_news_rl.py',
        REPO/'exp3_training_transfer/mechanism_family/run_mechanism_rl.py',
        REPO/'exp3_training_transfer/biased_news/forecast_scoring.py']
    report=dict(status='pass',model_key=args.model_key,train_presentations=len(schedule),dev_markets=len(dev),max_prompt_tokens=max(lengths),base_revision=manifest['revision'],
        max_evaluation_prompt_tokens=max(eval_lengths),training_gpus=8,actor_tensor_parallel=4,learner_ranks=4,evaluation_tensor_parallel=8,
        dataset_manifest_sha256=digest(data/'manifest.json'),train_schedule_order_sha256=order_hash,
        runtime_source_sha256={str(p.relative_to(REPO)):digest(p) for p in sources},
        package_versions={p:version(p) for p in ['torch','transformers','vllm','deepspeed','peft','datasets']})
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
