"""Compute paired checkpoint differences within the same five trajectories."""
import json
import extension as ext
import analyze_extension as single
import analyze_core as analyze
import evaluate_locked_test as endpoint
import evaluate_scale_holdout as scale


def main():
    plan,manifest=ext.load(ext.HERE)
    spec=manifest['roster'][ext.MODEL_KEY]
    reports={}
    for step in (25,50):
        ext.CHECKPOINT_STEP=step
        # Each point analyzer revalidates raw outputs, checkpoint hashes and all
        # historical sources. Do not substitute the previous 25-only campaign.
        single.main()
        reports[step]=ext.read(ext.HERE/'results'/f'step_{step:03d}'/'analysis.json')
    markets=list({r['task_id']:r for r in plan}.values())
    weights=analyze.bootstrap_weights(markets)
    paired={step:reports[step]['models'][ext.MODEL_KEY]['per_market'] for step in (25,50)}
    metrics=[k for k in paired[25]['base'][0] if not k.startswith('conditional_')]
    comparisons={}
    for metric in metrics:
        per_seed={}
        for system in ext.study.SYSTEMS[1:]:
            before=paired[25][system];after=paired[50][system]
            per_seed[system]=[b[metric]-a[metric] if a[metric] is not None and b[metric] is not None else None for a,b in zip(before,after)]
        means=[sum(values)/len(ext.SEEDS) if all(v is not None for v in values) else None for values in zip(*per_seed.values())]
        comparisons[metric]={'mean_50_minus_25':analyze.interval(means,weights),
            'per_seed':{s:analyze.interval(v,weights) for s,v in per_seed.items()}}
    historical={}
    for cohort,rows in [('test1024',endpoint.read_jsonl(ext.HERE.parent/'data/exp3b_registered/test.tasks.jsonl')),
                        ('scale318',scale.validate_holdout()[0])]:
        losses={}
        for step in (25,50):
            ext.CHECKPOINT_STEP=step
            tables={}
            for system in ext.study.SYSTEMS[1:]:
                saved=ext.study.read_jsonl(ext.result_dir(system)/'historical'/(cohort+'.jsonl'))
                tables[system]={r['task_id']:r['probability'] for r in saved}
            losses[step]=[sum(endpoint.losses(t[r['task_id']],bool(r['settlement_yes']))[0] for t in tables.values())/len(ext.SEEDS) for r in rows]
        historical[cohort]={'mean_brier_25':sum(losses[25])/len(rows),'mean_brier_50':sum(losses[50])/len(rows),
            'brier_50_minus_25':endpoint.cluster_bootstrap_delta(rows,losses[50],losses[25])}
    result={'status':'complete_exploratory_matched','model_key':ext.MODEL_KEY,'seeds':list(ext.SEEDS),
        'evaluation_steps':[25,50],'run_training_rounds':50,'registration':ext.artifact(ext.HERE/'registration.json'),
        'sources':{str(step):ext.artifact(ext.HERE/'results'/f'step_{step:03d}'/'analysis.json') for step in (25,50)},
        'comparisons_50_minus_25':comparisons,'historical':historical,
        'note':'Within-run checkpoint comparisons, matched markets and seeds. Exploratory intervals conditional on these five seeds; no cross-model or sequential-look adjustment.'}
    ext.study.write_new(ext.HERE/'results/matched_analysis.json',result)
    print(json.dumps(comparisons['paired_success'],indent=2))


if __name__=='__main__':main()
