"""Seed-averaged branch effects with paired connected-family bootstrap CIs."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from build_wcug_per_seed_table import inference, paragraph, word_table, markdown, losses

OUT = Path(__file__).resolve().parent
POLY = OUT.parent/'exp3_training_transfer/polymarket'
SOURCES = {}
KEYS = ['positive_success','negative_success','neutral_unchanged','neutral_absolute','paired_success']


def read(path, lines=False):
    data = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(data).hexdigest()
    return [json.loads(s) for s in data.splitlines() if s] if lines else json.loads(data)


def main():
    saved = read(OUT/'wcug_direction_breakdown.json')
    results = []
    all_differences = []
    historical_rows = read(POLY/'data/exp3b_registered/test.tasks.jsonl', True)
    historical_differences = []
    reference_rows = None
    for size in ['4b','8b','14b']:
        model = f'Qwen3-{size.upper()}'
        campaign = POLY/f'qwen3_{size}_matched50_20261109'
        extension = POLY/f'qwen3_{size}_matched50_seeds5_20261110'
        seeds = [42,43,44,45,46] if size in ['4b','8b'] else [42,43,44]
        plan = read(campaign/'plan.jsonl', True)
        rows = list({r['task_id']:r for r in plan}.values())
        ids = [r['task_id'] for r in rows]
        if reference_rows is None:
            reference_rows = rows
        else:
            assert rows==reference_rows
        arrays = {}
        historical = {}
        for system in ['base']+[f'seed_{s}' for s in seeds]:
            source = extension if system in ['seed_45','seed_46'] else campaign
            folder = source/'results'/('base' if system=='base' else f'step_050/{system}')
            records = read(folder/'responses.jsonl',True)
            table = {(r['task_id'],r['branch']):r for r in records}
            assert len(table)==len(records)==len(plan)
            assert set(table)=={(r['task_id'],r['branch']) for r in plan}
            for r in records:
                assert len(r['draws'])==5 and all(0<=p<=1 for p in r['draws'])
                assert abs(sum(r['draws'])/5-r['probability'])<1e-12
            probs = {b:np.array([table[t,b]['probability'] for t in ids]) for b in ['none','supportive','opposing','orthogonal']}
            pro=probs['supportive']-probs['none']
            anti=probs['opposing']-probs['none']
            neutral=probs['orthogonal']-probs['none']
            arrays[system]=np.array([pro>0,anti<0,np.abs(neutral)<=1e-12,np.abs(neutral),(pro>0)&(anti<0)],dtype=float).T
            forecasts=read(folder/'historical/test1024.jsonl', True)
            forecasts_by_id={r['task_id']:r for r in forecasts}
            assert len(forecasts_by_id)==len(forecasts)==len(historical_rows)
            assert set(forecasts_by_id)=={r['task_id'] for r in historical_rows}
            historical[system]=np.array([losses(forecasts_by_id[r['task_id']]['probability'],bool(r['settlement_yes']))[0] for r in historical_rows])
        base=arrays['base']
        trained=np.mean([arrays[f'seed_{s}'] for s in seeds],axis=0)
        differences=trained-base
        # Averaging metrics after scoring each seed must reproduce the earlier
        # per-seed report, without treating question×seed pairs as independent.
        per_seed=[r for r in saved['results'] if r['model']==model]
        assert len(per_seed)==len(seeds)
        for k,key in enumerate(KEYS):
            assert abs(differences[:,k].mean()-np.mean([r['change'][key] for r in per_seed]))<1e-12
            assert abs(base[:,k].mean()-saved['base_by_model'][model][key])<1e-12
        all_differences.append(differences)
        results.append(dict(model=model,seeds=seeds,base=dict(zip(KEYS,base.mean(axis=0))),trained=dict(zip(KEYS,trained.mean(axis=0)))))
        historical_mean=np.mean([historical[f'seed_{s}'] for s in seeds],axis=0)
        historical_differences.append(historical_mean-historical['base'])
        results[-1]['base']['brier']=float(historical['base'].mean())
        results[-1]['trained']['brier']=float(historical_mean.mean())
    stats=inference(reference_rows,np.concatenate(all_differences,axis=1),2026111103)
    historical_stats=inference(historical_rows,np.array(historical_differences).T,2026111104)
    for i,r in enumerate(results):
        r['effects']={key:dict(stats[i*len(KEYS)+j]) for j,key in enumerate(KEYS)}
        r['effects']['brier']=dict(historical_stats[i])
    primary_metrics=['brier','positive_success','negative_success','neutral_unchanged']
    tests=[r['effects'][key] for r in results for key in primary_metrics]
    previous=0.
    for rank,index in enumerate(sorted(range(len(tests)),key=lambda i:tests[i]['p_raw'])):
        previous=min(1.,max(previous,(len(tests)-rank)*tests[index]['p_raw']))
        tests[index]['p_holm_12']=previous
    headers=['Model','Seeds','Brier Δ [95% CI]','Positive success Δ [95% CI]','Negative success Δ [95% CI]','Neutral unchanged Δ [95% CI]']
    def fmt(v):
        return f"{100*v['change']:+.2f} [{100*v['ci95_low']:+.2f}, {100*v['ci95_high']:+.2f}]"
    def fmt_brier(v):
        return f"{v['change']:+.5f} [{v['ci95_low']:+.5f}, {v['ci95_high']:+.5f}]"
    table=[[r['model'],str(len(r['seeds'])),fmt_brier(r['effects']['brier'])]+[fmt(r['effects'][key]) for key in KEYS[:3]] for r in results]
    secondary_headers=['Model','Seeds','Neutral absolute movement Δ [95% CI]','Paired directional success Δ [95% CI]']
    secondary=[[r['model'],str(len(r['seeds'])),fmt(r['effects']['neutral_absolute']),fmt(r['effects']['paired_success'])] for r in results]
    note=('All changes are trained minus base. Brier changes are in Brier-score units; all other effects and intervals are in percentage points (pp). Results average seeds 42–46 for Qwen3-4B/8B and 42–44 for Qwen3-14B, at 50 training rounds. Positive success means increasing YES probability after supportive evidence; negative success means decreasing it after opposing evidence. Neutral unchanged means no movement after irrelevant evidence, allowing only 1e-12 probability units for floating-point arithmetic. Lower Brier and larger success/unchanged rates indicate improvement; smaller neutral absolute movement indicates improvement. Each evidence condition’s probability averages five sampled forecasts before scoring; historical Brier uses one greedy forecast per question.')
    methods=('For each question, score each training seed separately, average its metric across seeds, and subtract the same model’s base metric. Compute the question-weighted mean of these paired differences. The 95% percentile intervals use 100,000 bootstrap resamples of connected market families: 466 families over 1,024 questions for Brier, and 221 families over 316 questions for updating. Each family is resampled jointly across all seeds, models, and branches within its cohort. This preserves shared-question, shared-base, and within-family dependence. Intervals are conditional on the observed training seeds and saved forecasts: they do not include uncertainty over new training runs. They are exploratory, unadjusted for multiple comparisons or sequential inspection, and are not averages of per-seed confidence limits. The branch-specific breakdown is post-hoc. Exact-neutrality rates are sensitive to sampling/output precision; the average absolute neutral movement is supplied as a complementary stability measure.')
    test_methods=('P-values test zero mean trained-minus-base change using a two-sided, null-centered paired family bootstrap with the same 100,000 resamples. Subtract the observed change from each bootstrap mean to construct the approximate null distribution; p=(1+number of null samples with absolute magnitude at least as large as the observed change)/100001. Holm correction covers the 12 displayed model-by-outcome tests (three models × four outcomes). It does not correct for earlier sequential inspection, choice of outcomes after observing results, or all other tests in this project. These tests condition on the observed training seeds and saved responses; they do not support inference over new training seeds. Percentile confidence intervals and null-centered tests are different bootstrap constructions and need not agree at the .05 boundary. Complementary paired-success and neutral-movement p-values are stored separately as unadjusted exploratory results and are not part of the 12-test correction. A nonsignificant result is not evidence of equivalence.')
    pheaders=['Model','Outcome','Change [95% CI]','Raw p','Holm p (12 tests)']
    labels=['Brier','Positive success (pp)','Negative success (pp)','Neutral unchanged (pp)']
    prows=[]
    for r in results:
        for key,label in zip(primary_metrics,labels):
            v=r['effects'][key]
            prows.append([r['model'],label,fmt_brier(v) if key=='brier' else fmt(v),f"{v['p_raw']:.5f}",f"{v['p_holm_12']:.5f}"])
    md=markdown(headers,table)+'\n\n'+note+'\n\n## Complementary measures\n\n'+markdown(secondary_headers,secondary)+'\n\n'+methods+'\n\n## Paired tests for seed-averaged effects\n\n'+markdown(pheaders,prows)+'\n\n'+test_methods+'\n'
    (OUT/'wcug_seed_average_directional.md').write_text(md)
    with (OUT/'wcug_seed_average_directional.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','seeds','metric','base','trained','change','ci95_low','ci95_high','questions','families','p_raw','p_holm_12'])
        for r in results:
            for key,v in r['effects'].items():
                w.writerow([r['model'],len(r['seeds']),key,r['base'][key],r['trained'][key],v['change'],v['ci95_low'],v['ci95_high'],v['questions'],v['families'],v['p_raw'],v.get('p_holm_12','')])
    with (OUT/'wcug_seed_average_pvalues.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(pheaders);w.writerows(prows)
    (OUT/'wcug_seed_average_directional.json').write_text(json.dumps(dict(results=results,methods=methods,test_methods=test_methods,definitions=note,bootstrap_repetitions=100000,rng_seed=2026111103,historical_rng_seed=2026111104,sources=SOURCES,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    body=paragraph('Average effects across training seeds',True,24)+word_table(headers,table,[1100,400,2520,2020,2020,2020])+paragraph(note,size=18)
    body+=paragraph('Complementary measures',True,22)+word_table(secondary_headers,secondary,[1300,500,4140,4140])+paragraph(methods,size=18)
    body+='<w:p><w:r><w:br w:type="page"/></w:r></w:p>'+paragraph('Paired tests for seed-averaged effects',True,24)+word_table(pheaders,prows,[1200,2200,4280,1200,1200])+paragraph(test_methods,size=18)
    doc='<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+body+'<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080"/></w:sectPr></w:body></w:document>'
    with zipfile.ZipFile(OUT/'wcug_per_seed_table.docx') as z:
        parts={name:z.read(name) for name in z.namelist()}
    parts['word/document.xml']=doc.encode()
    with zipfile.ZipFile(OUT/'wcug_seed_average_directional.docx','w',zipfile.ZIP_DEFLATED) as z:
        for name,data in parts.items():z.writestr(name,data)
    print(markdown(headers,table))
    print(markdown(secondary_headers,secondary))
    print(markdown(pheaders,prows))


if __name__=='__main__':
    main()
