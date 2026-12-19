"""Descriptive branch-specific updating rates from saved five-draw forecasts."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from build_wcug_per_seed_table import paragraph, word_table, markdown

OUT = Path(__file__).resolve().parent
POLY = OUT.parent / 'exp3_training_transfer/polymarket'
SOURCES = {}


def read(path, lines=False):
    data = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(data).hexdigest()
    return [json.loads(s) for s in data.splitlines() if s] if lines else json.loads(data)


def main():
    results = []
    bases = {}
    for size in ['4b', '8b', '14b']:
        campaign = POLY / f'qwen3_{size}_matched50_20261109'
        extension = POLY / f'qwen3_{size}_matched50_seeds5_20261110'
        seeds = [42,43,44,45,46] if size in ['4b','8b'] else [42,43,44]
        analysis = read((extension if len(seeds)==5 else campaign)/'results/step_050/analysis.json')
        plan = read(campaign/'plan.jsonl', True)
        ids = list(dict.fromkeys(r['task_id'] for r in plan))
        assert len(ids)==316
        systems = {}
        for system in ['base']+[f'seed_{seed}' for seed in seeds]:
            source = extension if system in ['seed_45','seed_46'] else campaign
            folder = source/'results'/('base' if system=='base' else f'step_050/{system}')
            records = read(folder/'responses.jsonl', True)
            table = {(r['task_id'],r['branch']):r for r in records}
            assert len(table)==len(records)==len(plan)
            assert set(table)=={(r['task_id'],r['branch']) for r in plan}
            for r in records:
                assert len(r['draws'])==5 and all(0<=x<=1 for x in r['draws'])
                assert abs(sum(r['draws'])/5-r['probability'])<1e-12
            probs = {branch:np.array([table[t,branch]['probability'] for t in ids]) for branch in ['none','supportive','opposing','orthogonal','repeated']}
            pro = probs['supportive']-probs['none']
            anti = probs['opposing']-probs['none']
            neutral = probs['orthogonal']-probs['none']
            paired = ((pro>0)&(anti<0)).astype(float)
            saved = analysis['models'][f'qwen3_{size}']['per_market'][system]
            assert np.array_equal(paired,[r['paired_success'] for r in saved])
            # Only a numerical tolerance for floating-point means, not a
            # behavioral success threshold of one/three percentage points.
            unchanged = np.abs(neutral)<=1e-12
            stats = dict(positive_success=float(np.mean(pro>0)),negative_success=float(np.mean(anti<0)),
                         neutral_unchanged=float(unchanged.mean()),neutral_absolute=float(np.abs(neutral).mean()),
                         neutral_increase=float(np.mean(neutral>1e-12)),neutral_decrease=float(np.mean(neutral< -1e-12)),
                         paired_success=float(paired.mean()),n_questions=len(ids))
            assert abs(stats['neutral_unchanged']+stats['neutral_increase']+stats['neutral_decrease']-1)<1e-12
            systems[system] = stats
        model = f'Qwen3-{size.upper()}'
        bases[model] = systems['base']
        for seed in seeds:
            base, trained = systems['base'],systems[f'seed_{seed}']
            delta = {k:trained[k]-base[k] for k in base if k!='n_questions'}
            results.append(dict(model=model,seed=seed,base=base,trained=trained,change=delta))
    headers = ['Model','Seed','Positive success Δ (pp)','Negative success Δ (pp)','Neutral unchanged Δ (pp)']
    keys = ['positive_success','negative_success','neutral_unchanged']
    rows = [[r['model'],str(r['seed'])]+[f"{100*r['change'][k]:+.2f}" for k in keys] for r in results]
    raw_headers = ['Model','Seed','Positive success: base → trained (%)','Negative success: base → trained (%)','Neutral unchanged: base → trained (%)','Neutral mean absolute change: base → trained (pp)']
    raw_rows = [[r['model'],str(r['seed'])]+[f"{100*r['base'][k]:.2f} → {100*r['trained'][k]:.2f}" for k in keys+['neutral_absolute']] for r in results]
    definitions = ('Positive/supportive success means p(supportive)>p(no evidence); negative/opposing success means p(opposing)<p(no evidence). Neutral refers to orthogonal/irrelevant information, not the no-evidence or repeated-price condition. Neutral unchanged means p(irrelevant)=p(no evidence), allowing only 1e-12 probability units for floating-point arithmetic. No substantive movement threshold is imposed. Each probability averages five sampled forecasts. All rates use 316 questions and the same model-specific base; each trained row is a separate 50-round seed. Changes are trained minus base in percentage points (pp). These conditions are evaluated separately, not disjoint categories of a common success count. Paired directional success requires supportive and opposing success on the same question and is not their average.')
    limits = ('This branch breakdown is descriptive and was requested after inspecting the paired endpoint. Exact neutrality is a stringent stability diagnostic sensitive to sampling and output precision; it is not a previously validated success criterion. The mean absolute neutral movement is provided alongside it: smaller values indicate greater stability. Existing p-values for paired success do not apply to these newly separated endpoints. No significance tests are added for this breakdown.')
    text = markdown(headers, rows)+'\n\n'+definitions+'\n\n## Absolute rates and neutral movement\n\n'+markdown(raw_headers,raw_rows)+'\n\n'+limits+'\n'
    (OUT/'wcug_direction_breakdown.md').write_text(text)
    for name, heads, data in [('wcug_direction_breakdown.csv',headers,rows),('wcug_direction_breakdown_absolute.csv',raw_headers,raw_rows)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(heads);w.writerows(data)
    (OUT/'wcug_direction_breakdown.json').write_text(json.dumps(dict(results=results,base_by_model=bases,definitions=definitions,limitations=limits,sources=SOURCES,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    body = paragraph('Positive, negative, and neutral evidence: per-seed changes',True,24)
    body += word_table(headers,rows,[1500,500,2600,2600,2880])+paragraph(definitions,size=18)
    body += '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'+paragraph('Absolute rates and neutral movement',True,24)
    body += word_table(raw_headers,raw_rows,[1300,500,2000,2000,2000,2280])+paragraph(limits,size=18)
    doc = '<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+body+'<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080"/></w:sectPr></w:body></w:document>'
    with zipfile.ZipFile(OUT/'wcug_per_seed_table.docx') as z:
        parts={name:z.read(name) for name in z.namelist()}
    parts['word/document.xml']=doc.encode()
    with zipfile.ZipFile(OUT/'wcug_direction_breakdown.docx','w',zipfile.ZIP_DEFLATED) as z:
        for name,data in parts.items():z.writestr(name,data)
    print(markdown(headers,rows))
    print('Base rates:', json.dumps(bases))


if __name__=='__main__':
    main()
