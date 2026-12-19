"""Descriptive checkpoint curves; incomplete checkpoints remain explicitly pending."""
import json,os,argparse
from pathlib import Path
import common
import analyze
import evaluate_locked_test as endpoint

def checked_news(folder,plan):
    if not (folder/'completion.json').exists():return None
    done=common.ext.read(folder/'completion.json');meta=common.ext.read(folder/'manifest.json')
    for name,key in [('manifest.json','manifest_sha256'),('responses.jsonl','responses_sha256')]:
        if common.ext.study.sha(folder/name)!=done[key]:raise ValueError('News artifact changed')
    records=common.ext.study.read_jsonl(folder/'responses.jsonl')
    if len(common.ext.validate_records(records,plan,meta['system'],meta['rendered_prompt_hashes']))!=len(plan):raise ValueError('Incomplete news roster')
    table={(r['task_id'],r['branch']):r['probability'] for r in records}
    ids=list(dict.fromkeys(r['task_id'] for r in plan))
    return [analyze.metrics({b:table[(tid,b)] for b in common.ext.study.BRANCHES}) for tid in ids],meta

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--item',type=Path);args=parser.parse_args()
    common.check_sources();plan,_=common.ext.load(common.DESIGN)
    rows=list({r['task_id']:r for r in plan}.values());weights=analyze.bootstrap_weights(rows)
    base={k:checked_news(common.FINAL/k/'base',plan) for k in common.ext.study.REPORTS}
    metrics=['paired_success','paired_success_1pp','paired_success_3pp','direction_accuracy','orthogonal_absolute','repeated_absolute','signed_directional']
    results=[]
    for f in ([args.item] if args.item else sorted((common.HERE/'items').glob('*.json'))):
        item=common.ext.read(f);point=common.HERE/'results'/item['key']
        news_folder=common.FINAL/item['model_key']/item['system'] if item['lineage']=='original' and item['step'] in [0,301] else point
        news=checked_news(news_folder,plan);result={k:item[k] for k in ['key','model_key','system','seed','step','lineage']}
        result['news_status']='complete' if news else 'pending'
        if news:
            per,meta=news;base_per,base_meta=base[item['model_key']]
            for key in ['rendered_prompt_hashes','decoding','execution','base_file_hashes']:
                if meta[key]!=base_meta[key]:raise ValueError('News/base conditions differ: '+key)
            result['news']={k:analyze.interval([r[k] for r in per],weights) for k in metrics}
            result['news_minus_base']={k:analyze.interval([x[k]-b[k] if x[k] is not None and b[k] is not None else None for x,b in zip(per,base_per)],weights) for k in metrics}
            result['controls_below_2pp']={k:result['news'][k]['n_valid']==316 and result['news'][k]['high']<.02 for k in ['orthogonal_absolute','repeated_absolute']}
        hist=point/'historical';result['historical_status']='pending'
        if (hist/'completion.json').exists():
            done=common.ext.read(hist/'completion.json')
            for name,digest in done['files_sha256'].items():
                if common.ext.study.sha(hist/name)!=digest:raise ValueError('Historical output changed')
            result['historical_status']='complete';result['historical']={}
            for cohort,targets in [('test1024',endpoint.read_jsonl(common.POLY/'data/exp3b_registered/test.tasks.jsonl')),('scale318',common.ext.study.validate_holdout()[0])]:
                records=common.ext.study.read_jsonl(hist/(cohort+'.jsonl'));table={r['task_id']:r for r in records}
                if len(table)!=len(records) or set(table)!={r['task_id'] for r in targets}:raise ValueError('Historical roster mismatch')
                for r in records:
                    values=[endpoint.parse_yes_probability(s) for s in r['responses']]
                    expected=values[0] if cohort=='test1024' else common.ext.aggregate_draws(values)
                    if values!=r['draws'] or expected!=r['probability']:raise ValueError('Historical parse mismatch')
                result['historical'][cohort]=endpoint.summarize([table[r['task_id']]['probability'] for r in targets],targets)
        results.append(result)
    out=common.HERE/'summaries';out.mkdir(exist_ok=True)
    report=dict(status='exploratory_trajectory',at=common.ext.now(),points=results,note='Full fixed grid, all seeds, original and replay lineages kept separate. Descriptive market-family intervals; no sequential-look correction or checkpoint selection. Replay outputs are not reconstructed original weights.')
    target=out/f"summary_{args.item.stem if args.item else 'all'}_{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(target)
    print(json.dumps(dict(summary=str(target),news_complete=sum(r['news_status']=='complete' for r in results),historical_complete=sum(r['historical_status']=='complete' for r in results),points=len(results))))

if __name__=='__main__':main()
