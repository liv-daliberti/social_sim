"""Build per-seed WCUG tables from saved predictions; no model inference.

Run with OPENBLAS_NUM_THREADS=1 python paper/build_wcug_per_seed_table.py.
Inference is over connected market families, conditional on each fitted model.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile
from xml.sax.saxutils import escape

import numpy as np

OUT = Path(__file__).resolve().parent
POLY = OUT.parent / 'exp3_training_transfer/polymarket'
sys.path.insert(0, str(POLY / 'scripts'))
from family_clusters import connected_index_groups
from evaluate_locked_test import losses

B = 100_000
SOURCES = {}


def read(path, lines=False):
    data = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(data).hexdigest()
    return [json.loads(s) for s in data.splitlines() if s] if lines else json.loads(data)


def inference(rows, differences, rng_seed):
    """Paired cluster percentile CIs and two-sided null-centered bootstrap tests.

    Draw G complete connected families with replacement. Keep question weighting
    via the resampled total question count. Center each per-question difference
    at the observed mean for the null distribution; do not resample training seeds.
    """
    groups = connected_index_groups(rows)
    n = np.array([len(g) for g in groups])
    sums = np.array([differences[g].sum(axis=0) for g in groups])
    observed = differences.mean(axis=0)
    rng = np.random.default_rng(rng_seed)
    samples = []
    for start in range(0, B, 1000):
        counts = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)),
                                 size=min(1000, B-start))
        samples.append((counts @ sums) / (counts @ n)[:, None])
    samples = np.concatenate(samples)
    low, high = np.quantile(samples, [.025, .975], axis=0)
    null = samples - observed
    p = (1 + (np.abs(null) >= np.abs(observed)-1e-14).sum(axis=0)) / (B+1)
    return [dict(change=float(observed[i]), ci95_low=float(low[i]),
                 ci95_high=float(high[i]), p_raw=float(p[i]),
                 questions=len(rows), families=len(groups))
            for i in range(len(observed))]


def paragraph(text, bold=False, size=20):
    return '<w:p><w:r><w:rPr>'+('<w:b/>' if bold else '')+f'<w:sz w:val="{size}"/>'+'</w:rPr><w:t xml:space="preserve">'+escape(text)+'</w:t></w:r></w:p>'


def word_table(headers, rows, widths):
    border = ''.join(f'<w:{edge} w:val="single" w:sz="4" w:color="B8C4CE"/>'
                     for edge in ['top','left','bottom','right','insideH','insideV'])
    s = '<w:tbl><w:tblPr><w:tblW w:w="10080" w:type="dxa"/><w:tblBorders>'+border+'</w:tblBorders></w:tblPr><w:tblGrid>'
    s += ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths)+'</w:tblGrid>'
    for i, row in enumerate([headers]+rows):
        s += '<w:tr>'+('<w:trPr><w:tblHeader/></w:trPr>' if i==0 else '')
        for width, text in zip(widths, row):
            s += f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>'
            s += ('<w:shd w:fill="E8EFF5"/>' if i==0 else '')+'</w:tcPr>'
            s += paragraph(text, i==0, 18)+'</w:tc>'
        s += '</w:tr>'
    return s+'</w:tbl>'


def markdown(headers, rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(r)+' |' for r in rows)


def main():
    historical = read(POLY/'data/exp3b_registered/test.tasks.jsonl', True)
    evidence = None
    hist_diffs, ev_diffs, labels = [], [], []
    for size in ['4b','8b','14b']:
        campaign = POLY/f'qwen3_{size}_matched50_20261109'
        seeds = [42,43,44,45,46] if size in ['4b','8b'] else [42,43,44]
        extension = POLY/f'qwen3_{size}_matched50_seeds5_20261110' if len(seeds)==5 else campaign
        plan = read(campaign/'plan.jsonl', True)
        rows = list({r['task_id']: r for r in plan}.values())
        if evidence is None:
            evidence = rows
        else:
            assert [(r['task_id'], sorted(r.items())) for r in rows] == [(r['task_id'], sorted(r.items())) for r in evidence]
        analysis = read(extension/'results/step_050/analysis.json')
        hist, success = {}, {}
        for system in ['base']+[f'seed_{s}' for s in seeds]:
            source = extension if system in ['seed_45','seed_46'] else campaign
            folder = source/'results'/('base' if system=='base' else f'step_050/{system}')
            records = read(folder/'historical/test1024.jsonl', True)
            table = {r['task_id']:r for r in records}
            assert len(table)==len(records)==len(historical)
            assert set(table)=={r['task_id'] for r in historical}
            assert all(r['probability'] is not None for r in records)
            hist[system] = np.array([losses(table[r['task_id']]['probability'],bool(r['settlement_yes']))[0] for r in historical])
            assert abs(hist[system].mean()-analysis['historical']['test1024']['models'][system]['brier'])<1e-12
            responses = read(folder/'responses.jsonl', True)
            t = {(r['task_id'],r['branch']):r['probability'] for r in responses}
            assert len(t)==len(responses)==len(plan)
            assert set(t)=={(r['task_id'],r['branch']) for r in plan}
            assert all(isinstance(p,(float,int)) and 0<=p<=1 for p in t.values())
            success[system] = np.array([float(t[r['task_id'],'supportive']>t[r['task_id'],'none'] and t[r['task_id'],'opposing']<t[r['task_id'],'none']) for r in rows])
            saved = analysis['models'][f'qwen3_{size}']['per_market'][system]
            assert np.array_equal(success[system], [r['paired_success'] for r in saved])
        for seed in seeds:
            labels.append((f'Qwen3-{size.upper()}',seed))
            hist_diffs.append(hist[f'seed_{seed}']-hist['base'])
            ev_diffs.append(success[f'seed_{seed}']-success['base'])
    hs = inference(historical,np.array(hist_diffs).T,2026111101)
    es = inference(evidence,np.array(ev_diffs).T,2026111102)
    tests = hs+es
    order = sorted(range(len(tests)),key=lambda i:tests[i]['p_raw'])
    prev = 0
    for rank,i in enumerate(order):
        prev = min(1.,max(prev,(len(tests)-rank)*tests[i]['p_raw']))
        tests[i]['p_holm'] = prev
    data = [dict(model=model,seed=seed,brier=h,paired_success=e) for (model,seed),h,e in zip(labels,hs,es)]
    headers = ['Model','Seed','Change in Brier','Change in paired directional success (pp)']
    rows = [[d['model'],str(d['seed']),f"{d['brier']['change']:+.6f}",f"{100*d['paired_success']['change']:+.2f}"] for d in data]
    sig_headers = ['Model','Seed','Metric','Change [95% CI]','Raw p',f'Holm p ({len(tests)} tests)']
    sig_rows = []
    for d in data:
        for metric, label, scale, prec in [('brier','Brier',1,4),('paired_success','Directional (pp)',100,2)]:
            v = d[metric]
            delta = f"{scale*v['change']:+.{prec}f} [{scale*v['ci95_low']:+.{prec}f}, {scale*v['ci95_high']:+.{prec}f}]"
            sig_rows.append([d['model'],str(d['seed']),label,delta,f"{v['p_raw']:.4f}",f"{v['p_holm']:.4f}"])
    note = ('Changes are trained minus the same model’s base. Each row is a separate training seed at 50 rounds (400 optimizer updates). Negative Brier and positive directional-success changes indicate improvement. Brier uses 1,024 questions; paired directional success uses 316 questions. pp denotes percentage points, not relative percent. Five response samples are averaged within each evidence condition before scoring.')
    methods = (f'Exploratory two-sided paired, null-centered family-cluster bootstrap tests of zero mean change, with {B:,} resamples. Entire connected families are resampled (466 for Brier; 221 for directional updating), preserving within-family dependence and question weighting. Null samples subtract the observed mean difference from each bootstrap mean; p=(1+number of null samples at least as extreme in absolute value as the observed change)/(100,001). Confidence intervals are unadjusted 95% percentile family-bootstrap intervals; tests and intervals need not agree exactly. Holm adjustment covers all {len(tests)} comparisons (five 4B seeds, five 8B seeds, and three 14B seeds, each with two outcomes). The tests assume independent family clusters and are approximate, not exact randomized-experiment tests. Inference conditions on each fitted seed and saved response draws; it does not estimate training-seed variability. This post-hoc analysis does not correct for earlier sequential inspection or other explored outcomes. A nonsignificant result is not evidence of equivalence.')
    md = markdown(headers,rows)
    (OUT/'wcug_per_seed_table.md').write_text(md+'\n\n'+note+'\n\n## Exploratory significance tests\n\n'+markdown(sig_headers,sig_rows)+'\n\n'+methods+'\n')
    for name, heads, body in [('wcug_per_seed_table.csv',headers,rows),('wcug_per_seed_significance.csv',sig_headers,sig_rows)]:
        with (OUT/name).open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(heads);writer.writerows(body)
    (OUT/'wcug_per_seed_statistics.json').write_text(json.dumps(dict(results=data,bootstrap_repetitions=B,methods=methods,sources=SOURCES,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    body=paragraph('Forecasting accuracy and evidence updating by training seed',True,24)+word_table(headers,rows,[1700,700,2500,5180])+paragraph(note,size=18)
    body+='<w:p><w:r><w:br w:type="page"/></w:r></w:p>'+paragraph('Exploratory significance tests',True,24)+word_table(sig_headers,sig_rows,[1300,500,1500,3380,1400,2000])+paragraph(methods,size=18)
    doc='<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+body+'<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080"/></w:sectPr></w:body></w:document>'
    with zipfile.ZipFile(OUT/'wcug_per_seed_table.docx','w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
        z.writestr('_rels/.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        z.writestr('word/document.xml',doc)
    print(md)
    print(markdown(sig_headers,sig_rows))


if __name__=='__main__':
    main()
