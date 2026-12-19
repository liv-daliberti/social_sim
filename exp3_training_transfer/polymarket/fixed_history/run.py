"""Run a frozen fixed-history design on one base and three original adapters."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from study import (HERE, REPORTS, SEEDS, SYSTEMS, DECODING, load_plan,
                   sha, text_sha, read_jsonl, write_new)
from evaluate_scale_holdout import format_prompt, generate_draws


def adapter_paths(spec, overrides):
    paths = {}
    for seed in SEEDS:
        item = spec['adapters'][str(seed)]
        path = Path(overrides.get(str(seed), item['local_path']))
        weights = path/'adapter_model.safetensors'
        if not weights.is_file() or sha(weights) != item['expected_sha256']:
            raise ValueError(f'Original seed {seed} adapter missing or hash mismatch: {weights}')
        config = json.loads((path/'adapter_config.json').read_text())
        if config.get('r') != 32:
            raise ValueError('Unexpected adapter rank')
        paths[str(seed)] = str(path.resolve())
    return paths


def local_model_files(path):
    """Require complete local files; no network model resolution at inference."""
    path = Path(path).resolve()
    if not (path/'config.json').is_file() or not (path/'tokenizer_config.json').is_file():
        raise ValueError('Supply a complete local base-model snapshot')
    index = path/'model.safetensors.index.json'
    weights = sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.is_file() else ['model.safetensors']
    files = weights + ['config.json', 'tokenizer_config.json', 'tokenizer.json']
    if index.is_file():
        files.append(index.name)
    for filename in files:
        if not (path/filename).is_file():
            raise ValueError(f'Missing model file: {path/filename}')
    return path, {f: sha(path/f) for f in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--model-key', choices=list(REPORTS), required=True)
    parser.add_argument('--model', type=Path, required=True, help='Exact original local base snapshot')
    parser.add_argument('--adapters-json', type=Path, help='Optional restored paths keyed by 42,43,44; hashes must match')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--tensor-parallel-size', type=int, default=1)
    parser.add_argument('--max-model-len', type=int, default=4096)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    plan, manifest = load_plan(args.plan)
    spec = manifest['roster'][args.model_key]
    overrides = json.loads(args.adapters_json.read_text()) if args.adapters_json else {}
    adapters = adapter_paths(spec, overrides)
    model, model_hashes = local_model_files(args.model)
    if spec.get('replication_base_manifest'):
        base_path = Path(spec['replication_base_manifest'])
        if sha(base_path) != spec['replication_base_manifest_sha256']:
            raise ValueError('Replication base manifest changed')
        pinned = json.loads(base_path.read_text())['files_sha256']
        if any(model_hashes.get(k) != v for k,v in pinned.items()):
            raise ValueError('Supplied base weights differ from the replication training base')
    model_config = json.loads((model/'config.json').read_text())
    for path in adapters.values():
        reference = Path(path)/'config.json'
        if not reference.is_file():
            raise ValueError('Restore the saved base config beside each original adapter')
        original_config = json.loads(reference.read_text())
        for field in ('model_type', 'vocab_size', 'hidden_size', 'intermediate_size',
                      'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads'):
            if model_config.get(field) != original_config.get(field):
                raise ValueError(f'Base architecture disagrees with original adapter config: {field}')
    if args.batch_size < 1:
        raise ValueError('batch-size must be positive')
    # No credential environment or API client is used in this evaluator.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    prompts = [format_prompt(tokenizer, row['prompt'], spec['template']) for row in plan]
    lengths = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    if max(lengths) + DECODING['max_tokens'] > args.max_model_len:
        raise ValueError('Prompt exceeds context capacity; truncation is prohibited')
    meta = dict(protocol_version=manifest['protocol_version'], model_key=args.model_key,
        checkpoint_lineage=manifest['checkpoint_lineage'],
        model_id=spec['model_id'], model_snapshot=str(model), model_file_hashes=model_hashes,
        adapters=adapters, adapter_hashes={s: sha(Path(p)/'adapter_model.safetensors') for s,p in adapters.items()},
        plan_sha256=manifest['plan_sha256'], plan_manifest_sha256=sha(args.plan/'manifest.json'),
        decoding=DECODING, systems=list(SYSTEMS), max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size, batch_size=args.batch_size,
        runner_sha256=sha(Path(__file__)), compiler_sha256=sha(HERE/'study.py'),
        protocol_sha256=sha(HERE/'PROTOCOL.md'), max_prompt_tokens=max(lengths),
        rendered_prompt_hashes=[text_sha(p) for p in prompts])
    if args.dry_run:
        print(json.dumps(dict(status='preflight_pass', model_key=args.model_key,
            n_prompts=len(plan), planned_forecasts=len(plan)*4*5,
            max_prompt_tokens=max(lengths))))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = args.out/'manifest.json'
    if metadata.exists():
        if json.loads(metadata.read_text()) != meta:
            raise ValueError('Incompatible resume: metadata changed')
    else:
        write_new(metadata, meta)
    raw = args.out/'responses.jsonl'
    existing = read_jsonl(raw) if raw.exists() else []
    seen = set()
    plan_keys = {(r['task_id'], r['branch']): r for r in plan}
    for record in existing:
        key = (record['system'], record['task_id'], record['branch'])
        expected = plan_keys.get(key[1:])
        if (key in seen or key[0] not in SYSTEMS or expected is None
                or record['prompt_sha256'] != expected['prompt_sha256']
                or len(record['draws']) != 5 or len(record['responses']) != 5):
            raise ValueError('Invalid existing response roster')
        seen.add(key)
    if len(seen) == len(plan)*4:
        if not (args.out/'completion.json').exists():
            write_new(args.out/'completion.json', dict(status='complete',
                responses_sha256=sha(raw), n_branches=len(plan)*4, n_draws=len(plan)*4*5,
                manifest_sha256=sha(metadata)))
        print('All planned responses already present; no model calls made.')
        return
    # Keep the complete raw response before analysis; valid model responses are never retried.
    import vllm
    from vllm.lora.request import LoRARequest
    llm = vllm.LLM(model=str(model), tokenizer=str(model), enable_lora=True,
        max_lora_rank=32, max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size, gpu_memory_utilization=0.90,
        trust_remote_code=True, enforce_eager=True)
    sampling = vllm.SamplingParams(**DECODING)
    for system in SYSTEMS:
        request = None if system == 'base' else LoRARequest(
            f"fixed_history_{system}", SEEDS.index(int(system[5:]))+1, adapters[system[5:]])
        pending = [i for i,r in enumerate(plan) if (system,r['task_id'],r['branch']) not in seen]
        for offset in range(0, len(pending), args.batch_size):
            indices = pending[offset:offset+args.batch_size]
            values, draws, responses = generate_draws(llm, [prompts[i] for i in indices], sampling, request)
            with raw.open('a') as f:
                for j,i in enumerate(indices):
                    r = plan[i]
                    record = dict(system=system, task_id=r['task_id'], branch=r['branch'],
                        prompt_sha256=r['prompt_sha256'], rendered_prompt_sha256=text_sha(prompts[i]),
                        probability=values[j], draws=draws[j], responses=responses[j])
                    f.write(json.dumps(record, sort_keys=True)+'\n')
                f.flush(); os.fsync(f.fileno())
            print(f'{system}: {min(offset+args.batch_size,len(pending))}/{len(pending)} pending branches saved', flush=True)
    write_new(args.out/'completion.json', dict(status='complete',
        responses_sha256=sha(raw), n_branches=len(plan)*4, n_draws=len(plan)*4*5,
        manifest_sha256=sha(metadata)))


if __name__ == '__main__':
    main()
