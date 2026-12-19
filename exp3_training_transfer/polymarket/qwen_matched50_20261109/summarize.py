"""Publish the four-size matched 25/50 comparison only when all pairs are complete."""
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
def artifact(path):return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    reg=read(HERE/'registration.json')
    for a in reg['artifacts']:
        if artifact(Path(a['path']))!=a:raise ValueError('Registered coordinator source changed')
    models={};sources={}
    lines=['# Matched Qwen3 checkpoints: 25 versus 50 rounds','',
        'Three fresh uninterrupted trajectories per size. Both checkpoints come from the same run. All results are exploratory.','',
        '| Model | Base | Round 25 | Round 50 | 50 minus 25 (pp), 95% interval |',
        '|---|---:|---:|---:|---:|']
    for size in (4,8,14,32):
        key=f'qwen3_{size}b';folder=HERE.parent/f'{key}_matched50_20261109'
        matched=read(folder/'results/matched_analysis.json')
        if matched['status']!='complete_exploratory_matched' or matched['seeds']!=[42,43,44] or matched['evaluation_steps']!=[25,50]:raise ValueError('Incomplete pair')
        if matched['registration']!=artifact(folder/'registration.json'):raise ValueError('Wrong model registration')
        for a in read(folder/'registration.json')['artifacts']:
            if artifact(Path(a['path']))!=a:raise ValueError('Changed campaign source')
        points={}
        for step in (25,50):
            path=folder/'results'/f'step_{step:03d}'/'analysis.json'
            if matched['sources'][str(step)]!=artifact(path):raise ValueError('Changed point report')
            report=read(path)
            if report['evaluation_step']!=step or report['run_training_rounds']!=50:raise ValueError('Wrong checkpoint')
            model=report['models'][key]
            if model['n_recorded_branches']!=6320:raise ValueError('Incomplete evidence roster')
            for system,receipt in report['sources'].items():
                r=folder/'results'/'base' if system=='base' else folder/'results'/f'step_{step:03d}'/system
                if receipt!=artifact(r/'completion.json'):raise ValueError('Changed evidence receipt')
                done=read(r/'completion.json')
                if done['responses_sha256']!=artifact(r/'responses.jsonl')['sha256'] or done['manifest_sha256']!=artifact(r/'manifest.json')['sha256']:raise ValueError('Changed evidence output')
            points[str(step)]={'systems':model['systems'],'comparisons':model['comparisons'],'historical':report['historical']}
        models[key]={'points':points,'matched':matched}
        sources[key]=artifact(folder/'results/matched_analysis.json')
        base=points['25']['systems']['base']['paired_success']['estimate']
        before=points['25']['comparisons']['paired_success']['trained_mean']['estimate']
        after=points['50']['comparisons']['paired_success']['trained_mean']['estimate']
        delta=matched['comparisons_50_minus_25']['paired_success']['mean_50_minus_25']
        lines.append(f'| {size}B | {100*base:.2f}% | {100*before:.2f}% | {100*after:.2f}% | {100*delta["estimate"]:+.2f} [{100*delta["low"]:+.2f}, {100*delta["high"]:+.2f}] |')
    result={'status':'complete_exploratory_matched','models':models,'sources':sources,'registration':artifact(HERE/'registration.json'),
        'seeds':[42,43,44],'evaluation_steps':[25,50],'note':'Fresh within-run comparisons; historical 25-only runs excluded. Qwen2.5-72B remains separate at25. Family-bootstrap intervals conditional on three seeds; versions/templates/topology differ across sizes.'}
    with (HERE/'results.json').open('x') as stream:json.dump(result,stream,indent=2)
    with (HERE/'RESULTS.md').open('x') as stream:stream.write('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
