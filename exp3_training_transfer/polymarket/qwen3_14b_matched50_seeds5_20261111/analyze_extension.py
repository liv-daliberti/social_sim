"""Final exploratory comparison, requiring base and all five completed seeds."""
from pathlib import Path
import json
import extension as ext
import study
import analyze_core as analyze
import evaluate_locked_test as endpoint
import evaluate_scale_holdout as scale


def historical_results(spec):
    result={}
    baseline=ext.read(ext.HERE.parent/'reports/exp3b_baselines.json')
    for cohort,rows in [('test1024',endpoint.read_jsonl(ext.HERE.parent/'data/exp3b_registered/test.tasks.jsonl')),
                        ('scale318',scale.validate_holdout()[0])]:
        forecasts={};sources={}
        for system in study.SYSTEMS:
            root=ext.result_dir(system)/'historical'
            done=ext.read(root/'completion.json');meta=ext.read(root/'manifest.json')
            if (done['status']!='complete' or meta['system']!=system
                    or meta['checkpoint']!=ext.resolve_adapter(spec,ext.MODEL_KEY,system)
                    or meta['base_manifest_sha256']!=spec['base']['sha256']
                    or meta['registration_sha256']!=study.sha(ext.source_campaign(system)/'registration.json')):
                raise ValueError('Historical provenance mismatch')
            for name,h in done['files_sha256'].items():
                if study.sha(root/name)!=h:raise ValueError('Historical output changed')
            records=study.read_jsonl(root/(cohort+'.jsonl'))
            table={r['task_id']:r for r in records}
            if len(records)!=len(table) or set(table)!={r['task_id'] for r in rows}:
                raise ValueError('Historical roster mismatch')
            for record in records:
                draws=[endpoint.parse_yes_probability(r) for r in record['responses']]
                value=draws[0] if cohort=='test1024' else scale.aggregate_draws(draws)
                if draws!=record['draws'] or value!=record['probability']:
                    raise ValueError('Historical raw-response mismatch')
            forecasts[system]=[table[r['task_id']]['probability'] for r in rows]
            sources[system]=ext.artifact(root/'completion.json')
        losses={s:[endpoint.losses(p,bool(r['settlement_yes']))[0] for p,r in zip(ps,rows)] for s,ps in forecasts.items()}
        trained=[sum(losses[s][i] for s in study.SYSTEMS[1:])/len(ext.SEEDS) for i in range(len(rows))]
        market=[float(r['market_yes_prob']) for r in rows]
        params=baseline['platt_parameters']
        platt=[endpoint.sigmoid(float(params['intercept'])+float(params['market_logit_slope'])*endpoint.logit(p)) for p in market]
        result[cohort]=dict(models={s:endpoint.summarize(ps,rows) for s,ps in forecasts.items()},
            trained_mean_brier=sum(trained)/len(rows),sources=sources,
            baselines={s:endpoint.summarize(ps,rows) for s,ps in [('market',market),('platt',platt)]},
            comparisons={name:endpoint.cluster_bootstrap_delta(rows,trained,values) for name,values in [
                ('trained_minus_base',losses['base']),
                ('trained_minus_market',[endpoint.losses(p,bool(r['settlement_yes']))[0] for p,r in zip(market,rows)]),
                ('trained_minus_platt',[endpoint.losses(p,bool(r['settlement_yes']))[0] for p,r in zip(platt,rows)])]})
    return result


def main():
    plan,m=ext.load(ext.HERE);records=[];sources={};spec=m['roster'][ext.MODEL_KEY]
    for system in study.SYSTEMS:
        d=ext.result_dir(system)
        meta=ext.read(d/'manifest.json');done=ext.read(d/'completion.json')
        if (done['status']!='complete' or meta['system']!=system or meta['model_key']!=ext.MODEL_KEY
                or meta['plan_manifest_sha256']!=study.sha(ext.source_campaign(system)/'manifest.json')
                or meta['decoding']!=study.DECODING or meta['execution']!=ext.EXECUTION
                or meta['checkpoint']!=ext.resolve_adapter(spec,ext.MODEL_KEY,system)
                or meta['base_manifest_sha256']!=spec['base']['sha256']):
            raise ValueError('System provenance mismatch')
        if done['responses_sha256']!=study.sha(d/'responses.jsonl') or done['manifest_sha256']!=study.sha(d/'manifest.json'):
            raise ValueError('Completed outputs changed')
        rows=study.read_jsonl(d/'responses.jsonl')
        if len(ext.validate_records(rows,plan,system,meta['rendered_prompt_hashes']))!=len(plan):raise ValueError('Missing prompts')
        records.extend(rows);sources[system]=ext.artifact(d/'completion.json')
    analyze.REPORTS=(ext.MODEL_KEY,)
    result=analyze.analyze(plan,{ext.MODEL_KEY:records})
    result['models'][ext.MODEL_KEY]['comparisons']['paired_success'].pop('trained_minus_base_familywise',None)
    result['historical']=historical_results(spec)
    result.update(status='complete_exploratory_extension',protocol_version=ext.VERSION,
        sources=sources,registration=ext.artifact(ext.HERE/'registration.json'),
        evaluation_step=ext.CHECKPOINT_STEP,run_training_rounds=50,
        note='Fresh uninterrupted 50-round runs; matched checkpoints at 25 and 50. Exploratory intervals conditional on the five seeds. No sequential-look or cross-model adjustment; checkpoint versions, templates and topology differ across sizes.')
    study.write_new(ext.HERE/'results'/f'step_{ext.CHECKPOINT_STEP:03d}'/'analysis.json',result)
    print(json.dumps(result['models'][ext.MODEL_KEY]['comparisons']['paired_success'],indent=2))


if __name__=='__main__':main()
