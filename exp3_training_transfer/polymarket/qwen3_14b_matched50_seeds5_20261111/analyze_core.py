"""Analyze every planned fixed-history market, preserving family dependence."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from study import (BRANCHES, SYSTEMS, REPORTS, load_plan, read_jsonl, write_new,
                   sha, connected_index_groups)
from evaluate_scale_holdout import aggregate_draws


def finite_probability(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and 0 <= x <= 1


def metrics(probabilities):
    """Failure-safe primary denominator; continuous outcomes remain missing."""
    base = probabilities.get('none')
    deltas = {b: (probabilities[b]-base if finite_probability(base)
                 and finite_probability(probabilities.get(b)) else None)
              for b in BRANCHES if b != 'none'}
    pro, anti = deltas['supportive'], deltas['opposing']
    result = {}
    for threshold, suffix in [(0, ''), (.01, '_1pp'), (.03, '_3pp')]:
        good_pro = pro is not None and pro > 0 and pro >= threshold-1e-12
        good_anti = anti is not None and anti < 0 and -anti >= threshold-1e-12
        result['paired_success'+suffix] = float(good_pro and good_anti)
    result['direction_accuracy'] = (float(pro is not None and pro > 0)
                                   + float(anti is not None and anti < 0))/2
    for b, delta in deltas.items():
        result[b+'_absolute'] = abs(delta) if delta is not None else None
    result['signed_directional'] = (pro-anti)/2 if pro is not None and anti is not None else None
    result['directional_absolute'] = (abs(pro)+abs(anti))/2 if pro is not None and anti is not None else None
    conditional = [(pro, 1), (anti, -1)]
    movers = [(d,s) for d,s in conditional if d is not None and abs(d) >= .03-1e-12]
    result['conditional_correct_count'] = sum(d*s > 0 for d,s in movers)
    result['conditional_eligible_count'] = len(movers)
    result['complete'] = float(all(finite_probability(probabilities.get(b)) for b in BRANCHES))
    return result


def bootstrap_weights(rows, repetitions=5000):
    groups = connected_index_groups(rows)
    rng = np.random.default_rng(20261106)
    draws = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=repetitions)
    membership = np.zeros((len(groups), len(rows)))
    for i,indices in enumerate(groups):
        membership[i,indices] = 1
    return draws @ membership


def interval(values, weights, simultaneous=False):
    a = np.array([np.nan if v is None else v for v in values], dtype=float)
    valid = np.isfinite(a)
    if not valid.any():
        return dict(estimate=None, low=None, high=None, n_valid=0)
    denom = weights[:, valid].sum(axis=1)
    sample = weights[:, valid] @ a[valid]
    sample = sample[denom > 0] / denom[denom > 0]
    alpha = .05/3 if simultaneous else .05
    return dict(estimate=float(a[valid].mean()),
        low=float(np.quantile(sample, alpha/2)), high=float(np.quantile(sample, 1-alpha/2)),
        n_valid=int(valid.sum()), coverage=1-alpha)


def analyze(plan, manifests_and_records, repetitions=5000):
    rows = list({r['task_id']: r for r in plan}.values())
    task_ids = [r['task_id'] for r in rows]
    expected = {(r['task_id'], r['branch']):r for r in plan}
    weights = bootstrap_weights(rows, repetitions)
    result = dict(n_markets=len(rows), n_families=len(connected_index_groups(rows)),
                  bootstrap_repetitions=repetitions, models={})
    for model_key in REPORTS:
        records = manifests_and_records.get(model_key, [])
        table = {}
        for r in records:
            key = (r['system'], r['task_id'], r['branch'])
            if key in table or key[0] not in SYSTEMS or key[1:] not in expected:
                raise ValueError('Duplicate or unplanned response')
            if r['prompt_sha256'] != expected[key[1:]]['prompt_sha256']:
                raise ValueError('Response uses a different prompt')
            if len(r['draws']) != 5 or any(x is not None and not finite_probability(x) for x in r['draws']):
                raise ValueError('Invalid draw record')
            value = aggregate_draws(r['draws'])
            if value != r['probability']:
                raise ValueError('Aggregate disagrees with saved draws')
            table[key] = value
        per_system = {s: [metrics({b:table.get((s,t,b)) for b in BRANCHES}) for t in task_ids]
                      for s in SYSTEMS}
        model = dict(n_recorded_branches=len(records), n_planned_branches=len(plan)*len(SYSTEMS),
                     systems={}, comparisons={}, per_market=per_system)
        metric_names = [k for k in per_system['base'][0] if not k.startswith('conditional_')]
        for system, items in per_system.items():
            summary = {metric: interval([i[metric] for i in items], weights) for metric in metric_names}
            correct = sum(i['conditional_correct_count'] for i in items)
            eligible = sum(i['conditional_eligible_count'] for i in items)
            summary['conditional_direction_accuracy_3pp'] = dict(
                rate=correct/eligible if eligible else None, eligible_packets=eligible)
            directional = summary['directional_absolute']['estimate']
            orthogonal = summary['orthogonal_absolute']['estimate']
            complete_magnitude = all(i['directional_absolute'] is not None and i['orthogonal_absolute'] is not None for i in items)
            summary['sensitivity_ratio'] = directional/orthogonal if complete_magnitude and orthogonal else None
            for branch in ['orthogonal', 'repeated']:
                stat = summary[branch+'_absolute']
                summary[branch+'_stability_below_2pp'] = (
                    stat['high'] < .02 if stat['n_valid'] == len(rows) else None)
            model['systems'][system] = summary
        for metric in metric_names:
            base = [m[metric] for m in per_system['base']]
            trained = []
            for i in range(len(rows)):
                values = [per_system[s][i][metric] for s in SYSTEMS[1:]]
                trained.append(sum(values)/len(SYSTEMS[1:]) if all(v is not None for v in values) else None)
            diff = [t-b if t is not None and b is not None else None for t,b in zip(trained,base)]
            model['comparisons'][metric] = dict(trained_mean=interval(trained, weights),
                                                trained_minus_base=interval(diff, weights))
            if metric == 'paired_success':
                model['comparisons'][metric]['trained_minus_base_familywise'] = interval(diff, weights, True)
        model['trained_control_stability'] = {}
        for branch in ['orthogonal', 'repeated']:
            stat = model['comparisons'][branch+'_absolute']['trained_mean']
            model['trained_control_stability'][branch] = (
                stat['high'] < .02 if stat['n_valid'] == len(rows) else None)
        result['models'][model_key] = model
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True,
        help='Directory containing model-key/manifest.json and responses.jsonl')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plan, manifest = load_plan(args.plan)
    records, sources = {}, {}
    for key in REPORTS:
        root = args.results/key
        if not (root/'responses.jsonl').exists():
            continue
        m = json.loads((root/'manifest.json').read_text())
        if (m['plan_manifest_sha256'] != sha(args.plan/'manifest.json')
                or m['model_key'] != key or m['decoding'] != manifest['decoding']
                or m['adapter_hashes'] != {s:d['expected_sha256'] for s,d in manifest['roster'][key]['adapters'].items()}):
            raise ValueError('Result manifest does not match this experiment')
        records[key] = read_jsonl(root/'responses.jsonl')
        sources[key] = dict(manifest_sha256=sha(root/'manifest.json'),
                            responses_sha256=sha(root/'responses.jsonl'))
    result = analyze(plan, records)
    result.update(protocol_version=manifest['protocol_version'], sources=sources,
                  n_source_markets=manifest.get('n_source_markets',manifest['n_markets']),
                  n_excluded=manifest.get('n_excluded',0),
                  exclusions_sha256=manifest.get('exclusions_sha256'),
                  checkpoint_lineage=manifest['checkpoint_lineage'],
                  analyzer_sha256=sha(Path(__file__)), plan_sha256=manifest['plan_sha256'])
    write_new(args.out, result)
    print(json.dumps({key: dict(recorded=r['n_recorded_branches'], planned=r['n_planned_branches'],
        primary=r['comparisons']['paired_success']) for key,r in result['models'].items()}, indent=2))


if __name__ == '__main__':
    main()
