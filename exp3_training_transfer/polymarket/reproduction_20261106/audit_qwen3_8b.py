"""Read-only audit of original and reproduced Qwen3-8B runs; JSON goes to stdout.

No model calls, checkpoint changes, or replacement experiment results.
Run from any directory using Python 3.9+.
"""
import ast
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import statistics as stats
import subprocess


HERE = Path(__file__).resolve().parent
POLY = HERE.parent
REPO = POLY.parents[1]
FIXED = POLY / 'fixed_history/artifacts/incremental_results_20261106'
SOURCES = {}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    SOURCES[str(path.relative_to(REPO))] = digest(path)
    return json.loads(path.read_text())


def log_data(path):
    SOURCES[str(path.relative_to(REPO))] = digest(path)
    text = re.sub(r'\x1b\[[0-9;]*m', '', path.read_text(errors='replace'))
    config = {}
    # Rich logs interleave workers and can wrap values. Compare readable scalar
    # fields, and use recorded manifests/checkpoint configs for other fields.
    for key, value in re.findall(r"│\s+'([^']+)': (.*)", text):
        if '/' not in key:
            try:
                config.setdefault(key, ast.literal_eval(value.rstrip().rstrip(',')))
            except (ValueError, SyntaxError):
                pass
    metrics = {}
    for key in ['misc/global_step', 'misc/query_step', 'misc/policy_sgd_step',
                'misc/pi_beta_version', 'actor/avg_reward', 'train/entropy',
                'train/policy_grad_norm_nan', 'train/policy_grad_norm_inf']:
        values = [float(x) for x in re.findall("'" + re.escape(key) + r"': ([-0-9.e+]+)", text)]
        assert values, (path, key)
        metrics[key] = dict(n=len(values), last=values[-1], maximum=max(values),
                            mean_last_25=stats.mean(values[-25:]))
    assert metrics['misc/global_step']['last'] == 300
    assert metrics['misc/query_step']['last'] == 38400
    assert metrics['misc/policy_sgd_step']['last'] == 2400
    assert metrics['misc/pi_beta_version']['last'] == 300
    assert metrics['train/policy_grad_norm_nan']['maximum'] == 0
    assert metrics['train/policy_grad_norm_inf']['maximum'] == 0
    assert 'DeepSpeed Basic Optimizer = AdamW' in text
    return dict(config=config, metrics=metrics)


def main():
    ledger = read(POLY / 'runs/exp3b_model_extension_20260824T012515Z.json')
    trainer = 'exp3_training_transfer/mechanism_family/run_mechanism_rl.py'
    original_source = subprocess.check_output(['git', 'show', '02a3781:' + trainer], cwd=REPO)
    assert hashlib.sha256(original_source).hexdigest() == ledger['trainer_sha256']
    result = dict(original_trainer_verified_in_git='02a3781', runs={}, historical={}, updating={})
    old_roots = sorted(POLY.glob('reports/train_qwen3_8b*308562*'))
    new_roots = sorted(HERE.glob('reports/full_qwen3_8b*'))
    assert len(old_roots) == len(new_roots) == 3
    model_manifest = read(HERE / 'manifests/qwen3_8b_base.json')
    scientific = ['seed', 'critic_type', 'prompt_template', 'learning_rate', 'lr_scheduler',
                  'lora_rank', 'lora_alpha', 'beta', 'num_ppo_epochs', 'num_samples',
                  'temperature', 'top_p', 'top_k', 'max_train', 'train_batch_size',
                  'train_batch_size_per_device', 'rollout_batch_size',
                  'rollout_batch_size_per_device', 'pi_buffer_maxlen_per_device',
                  'prompt_max_length', 'generate_max_length', 'zero_stage',
                  'sync_params_every', 'lora_sync_only', 'activation_offloading',
                  'structured_output', 'eval_steps', 'eval_temperature', 'eval_n']
    for seed, old, new in zip([42, 43, 44], old_roots, new_roots):
        a, b = log_data(old / 'train.log'), log_data(new / 'train.log')
        assert a['config']['seed'] == b['config']['seed'] == seed
        for key in scientific:
            assert key in a['config'] and key in b['config'], key
            assert a['config'][key] == b['config'][key], key
        assert digest(old / 'dataset_manifest.json') == digest(new / 'dataset_manifest.json') == ledger['dataset_manifest_sha256']
        done = read(new / 'completion.json')
        adapter = Path(done['final_adapter'])
        assert done['final_step'] == 301 and done['status'] == 'complete'
        assert digest(adapter / 'adapter_model.safetensors') == done['adapter_sha256']
        config = read(adapter / 'adapter_config.json')
        assert config['r'] == 32 and config['lora_alpha'] == 64
        assert config['base_model_name_or_path'] == model_manifest['snapshot']
        preflight = read(new / 'preflight.json')
        source_matches = {p: digest(REPO / p) == h for p, h in preflight['runtime_source_sha256'].items()}
        assert all(source_matches.values())
        curves = []
        for step in [0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 301]:
            x = read(next(old.glob(f'debug_*/eval_results/{step}.json')))
            y = read(next(new.glob(f'debug_*/eval_results/{step}.json')))
            assert len(x) == len(y) == 512
            assert all(i['format_input'] == j['format_input'] and i['reference'] == j['reference'] for i, j in zip(x, y))
            curves.append(dict(step=step, original_brier=1-stats.mean(i['scores'][0] for i in x),
                               reproduction_brier=1-stats.mean(i['scores'][0] for i in y),
                               identical_responses=sum(i['output'] == j['output'] for i, j in zip(x, y))))
        result['runs'][str(seed)] = dict(original=str(old.relative_to(REPO)), reproduction=str(new.relative_to(REPO)),
            scientific_settings={k:b['config'][k] for k in scientific},
            scalar_config_differences={k:[a['config'].get(k), b['config'].get(k)] for k in sorted(a['config'].keys() | b['config'].keys()) if a['config'].get(k) != b['config'].get(k)},
            original_metrics=a['metrics'], reproduction_metrics=b['metrics'], development_curve=curves,
            verified_adapter_sha256=done['adapter_sha256'], current_source_matches_preflight=source_matches)
    for cohort in ['test1024', 'scale318']:
        d = read(HERE / f'reports/evaluation_qwen3_8b/{cohort}.summary.json')
        result['historical'][cohort] = dict(original={s:v['brier'] for s,v in d['original_models'].items()},
            reproduction={s:v['brier'] for s,v in d['models'].items()},
            original_trained_mean=stats.mean(d['original_models'][f'seed_{s}']['brier'] for s in [42,43,44]),
            reproduction_trained_mean=d['trained_mean_brier'], reproduction_contrasts=d['comparisons'])
    analysis = read(FIXED / 'analysis.json')['models']['qwen3_8b']
    shared = None
    for system in ['base', 'seed_42', 'seed_43', 'seed_44']:
        root = FIXED / 'qwen3_8b' / system
        manifest, done = read(root / 'manifest.json'), read(root / 'completion.json')
        assert done['status'] == 'complete' and done['n_draws'] == 7900
        assert digest(root / 'responses.jsonl') == done['responses_sha256']
        assert digest(root / 'manifest.json') == done['manifest_sha256']
        execution = {k:manifest[k] for k in ['base_file_hashes', 'base_manifest_sha256', 'decoding', 'execution', 'rendered_prompt_hashes', 'plan_manifest_sha256']}
        assert shared is None or shared == execution
        shared = execution
        if system != 'base':
            assert manifest['checkpoint']['sha256'] == result['runs'][system[5:]]['verified_adapter_sha256']
        records = [json.loads(line) for line in (root / 'responses.jsonl').read_text().splitlines()]
        table = {}
        for r in records:
            assert r['system'] == system
            draws = [json.loads(response)['yes_prob'] for response in r['responses']]
            assert draws == r['draws'] and all(0 <= v <= 1 for v in draws)
            assert sum(draws)/5 == r['probability']
            branches = table.setdefault(r['task_id'], {})
            assert r['branch'] not in branches
            branches[r['branch']] = sum(Decimal(str(v)) for v in draws)/5
        assert len(table) == 316
        assert all(set(v) == {'none','supportive','opposing','orthogonal','repeated'} for v in table.values())
        paired = sum(v['supportive'] > v['none'] > v['opposing'] for v in table.values()) / 316
        assert abs(paired-analysis['systems'][system]['paired_success']['estimate']) < 1e-12
        result['updating'][system] = dict(verified_draws=len(records)*5, decimal_recomputed_paired_success=paired,
            metrics={k:analysis['systems'][system][k] for k in ['paired_success', 'paired_success_1pp',
                'conditional_direction_accuracy_3pp', 'sensitivity_ratio', 'directional_absolute',
                'orthogonal_absolute', 'repeated_absolute', 'complete']})
    result['updating_comparisons'] = analysis['comparisons']
    result['status'] = 'audit_checks_passed'
    result['sources_sha256'] = SOURCES
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
