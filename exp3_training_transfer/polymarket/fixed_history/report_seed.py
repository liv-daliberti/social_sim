"""Descriptive completed-seed comparison; never substitutes for the three-seed analysis."""
import argparse
from pathlib import Path
import json
import incremental as inc
import analyze
import study


def report(directory, results, key, system, out):
    if system not in study.SYSTEMS[1:]:
        raise ValueError('Select a registered training seed')
    plan, manifest = inc.load(directory)
    spec = manifest['roster'][key]
    tasks = list({r['task_id']: r for r in plan}.values())
    weights = analyze.bootstrap_weights(tasks)
    summaries, per_market, sources, coverage = {}, {}, {}, {}
    for selected in ['base', system]:
        root = Path(results)/key/selected
        meta = inc.read(root/'manifest.json')
        done = inc.read(root/'completion.json')
        if (meta['model_key'] != key or meta['system'] != selected
                or meta['plan_manifest_sha256'] != study.sha(Path(directory)/'manifest.json')
                or meta['decoding'] != study.DECODING or meta['execution'] != inc.EXECUTION
                or meta['checkpoint'] != inc.resolve_adapter(spec, key, selected)
                or meta['base_manifest_sha256'] != spec['base']['sha256']):
            raise ValueError('System provenance mismatch')
        if (done['status'] != 'complete' or done['responses_sha256'] != study.sha(root/'responses.jsonl')
                or done['manifest_sha256'] != study.sha(root/'manifest.json')):
            raise ValueError('Completed outputs changed')
        rows = study.read_jsonl(root/'responses.jsonl')
        if len(inc.validate_records(rows, plan, selected, meta['rendered_prompt_hashes'])) != len(plan):
            raise ValueError('Incomplete system coverage')
        table = {(r['task_id'], r['branch']): r['probability'] for r in rows}
        values = [analyze.metrics({b: table[(t['task_id'], b)] for b in study.BRANCHES}) for t in tasks]
        per_market[selected] = values
        names = [k for k in values[0] if not k.startswith('conditional_')]
        summaries[selected] = {k: analyze.interval([v[k] for v in values], weights) for k in names}
        coverage[selected] = dict(total_draws=sum(len(r['draws']) for r in rows),
            valid_draws=sum(v is not None for r in rows for v in r['draws']),
            complete_branch_predictions=sum(r['probability'] is not None for r in rows))
        sources[selected] = {name: inc.artifact(root/name) for name in ['manifest.json', 'completion.json', 'responses.jsonl']}
    contrasts = {}
    for name in summaries['base']:
        a = [v[name] for v in per_market['base']]
        b = [v[name] for v in per_market[system]]
        contrasts[name] = analyze.interval([y-x if x is not None and y is not None else None for x,y in zip(a,b)], weights)
    result = dict(status='descriptive_single_seed_partial_study',model_key=key,system=system,
        reported_at=inc.now(),n_markets=len(tasks),n_families=len(study.connected_index_groups(tasks)),
        bootstrap_repetitions=5000,systems=summaries,seed_minus_base=contrasts,parse_coverage=coverage,sources=sources,
        plan_manifest=inc.artifact(Path(directory)/'manifest.json'),analyzer=inc.artifact(Path(analyze.__file__)),
        reporting_script=inc.artifact(Path(__file__)),
        note='Completed seed only; not a three-seed estimate. Intervals are descriptive pointwise 95% family bootstrap intervals, not adjusted for repeated interim looks or multiple comparisons. All planned seeds remain required for the final analysis.')
    study.write_new(out,result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--results',type=Path,required=True)
    p.add_argument('--model-key',choices=list(study.REPORTS),required=True)
    p.add_argument('--system',choices=list(study.SYSTEMS[1:]),required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report(a.plan,a.results,a.model_key,a.system,a.out)
