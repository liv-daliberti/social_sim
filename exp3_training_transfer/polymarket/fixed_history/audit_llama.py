"""Read-only audit of Llama price anchoring and training development trajectories."""
from pathlib import Path
import json
import re
import sys
import statistics
import incremental as inc
import study

REPO=inc.HERE.parents[2]
sys.path.insert(0,str(REPO/'exp3_training_transfer/biased_news'))
from forecast_scoring import parse_yes_probability,score_binary_forecast


def main():
    plan,m=inc.load(inc.HERE/'artifacts/frozen_incremental_20261106')
    root=inc.HERE/'artifacts/incremental_results_20261106'
    rows,_=study.validate_holdout();source={r['task_id']:r for r in rows}
    result=dict(checked_at=inc.now(),interpretation='Evidence supports learned price anchoring; not proof that every implementation issue is excluded.',
        intervention={},development={},provenance={},numeric_checks={})
    key='llama3_1_8b'
    for system in ['base','seed_42']:
        d=root/key/system;meta=inc.read(d/'manifest.json');done=inc.read(d/'completion.json')
        assert meta['plan_manifest_sha256']==study.sha(inc.HERE/'artifacts/frozen_incremental_20261106/manifest.json')
        assert meta['checkpoint']==inc.resolve_adapter(m['roster'][key],key,system)
        assert done['responses_sha256']==study.sha(d/'responses.jsonl')
        assert done['manifest_sha256']==study.sha(d/'manifest.json')
        records=study.read_jsonl(d/'responses.jsonl')
        assert len(inc.validate_records(records,plan,system,meta['rendered_prompt_hashes']))==len(plan)
        result['provenance'][system]=inc.artifact(d/'manifest.json')
        base={r['task_id']:r['probability'] for r in records if r['branch']=='none'}
        metrics={}
        for branch in study.BRANCHES:
            subset=[r for r in records if r['branch']==branch]
            errors=[abs(r['probability']-source[r['task_id']]['market_yes_prob']) for r in subset]
            draws=[abs(v-source[r['task_id']]['market_yes_prob']) for r in subset for v in r['draws']]
            delta=[r['probability']-base[r['task_id']] for r in subset]
            metrics[branch]=dict(n=len(subset),mean_absolute_distance_from_market=statistics.mean(errors),
                within_1pp_of_market=sum(v<=.01+1e-12 for v in errors)/len(errors),
                fraction_draws_exactly_equal_market=sum(v<1e-8 for v in draws)/len(draws),
                unchanged_from_no_news=sum(abs(v)<1e-12 for v in delta),
                mean_absolute_update=statistics.mean(abs(v) for v in delta))
        result['intervention'][system]=metrics
    for d in sorted(inc.CAMPAIGN.glob('reports/full_llama*')):
        trajectory=[]
        assert study.sha(d/'trainer_source.py')==study.sha(REPO/'exp3_training_transfer/mechanism_family/run_mechanism_rl.py')
        assert study.sha(d/'base_manifest.json')==m['roster'][key]['base']['sha256']
        assert study.sha(d/'dataset_manifest.json')==study.sha(inc.CAMPAIGN.parent/'data/exp3b_registered/manifest.json')
        for f in sorted(d.glob('debug_*/eval_results/*.json'),key=lambda f:int(f.stem)):
            data=inc.read(f);errors=[];losses=[];market_losses=[];matches=0;invalid=0
            for row in data:
                ref=json.loads(row['reference']);text=row['output'][0];score=float(row['scores'][0])
                assert len(row['output'])==1 and len(row['scores'])==1
                p=parse_yes_probability(text);y=bool(ref['settlement_yes']);market=float(ref['market_yes_prob'])
                reward,_=score_binary_forecast(text,y,market)
                assert abs(reward-score)<1e-6
                if p is None:invalid+=1;losses.append(1.0)
                else:
                    losses.append((p-float(y))**2);errors.append(abs(p-market));matches+=abs(p-market)<1e-8
                market_losses.append((market-float(y))**2)
            trajectory.append(dict(step=int(f.stem),n=len(data),invalid=invalid,brier=statistics.mean(losses),
                market_brier=statistics.mean(market_losses),mean_absolute_distance_from_market=statistics.mean(errors),
                fraction_exact_market=matches/len(data),source=inc.artifact(f)))
        result['development'][d.name]=trajectory
        log=(d/'train.log').read_text(errors='replace');checks={}
        for metric in ['train/policy_grad_norm_nan','train/policy_grad_norm_inf']:
            values=[float(v) for v in re.findall("'"+re.escape(metric)+r"': ([0-9eE+.\-]+)",log)]
            checks[metric]=dict(n_records=len(values),nonzero=sum(v!=0 for v in values))
        result['numeric_checks'][d.name]=checks
    result['notes']=[
        'Development comparisons use historical outcomes; hypothetical news is evaluated only for updating behavior.',
        'The reward implementation returns 1 minus Brier loss. Recomputed every saved development reward and matched within 1e-6.',
        'The logged eval/accuracy measures reward exactly equal to 1, not ordinary binary classification accuracy.',
        'Training and inference both use the tokenizer auto chat wrapper with one user message and add_generation_prompt=True.',
        'Other seeds are still training; their development trajectories do not yet establish their intervention performance.',
        'No training runs, frozen materials, checkpoint selection, or scientific metrics were changed.']
    result['script']=inc.artifact(Path(__file__))
    out=inc.HERE/'artifacts/llama_diagnostic_20261106/audit.json'
    study.write_new(out,result)
    print(out)


if __name__=='__main__':main()
