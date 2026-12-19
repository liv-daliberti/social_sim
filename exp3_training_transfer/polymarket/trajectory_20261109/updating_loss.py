"""Render the existing evidence-updating outcomes as losses, without changing the test."""
from pathlib import Path
import argparse,csv,datetime,hashlib,json,os
HERE=Path(__file__).resolve().parent
MODELS=['qwen3_4b','qwen3_8b','llama3_1_8b','qwen3_32b']
TITLES=['Qwen3-4B','Qwen3-8B','Llama-3.1-8B','Qwen3-32B']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def invert(x):
    return dict(estimate=1-x['estimate'],low=1-x['high'],high=1-x['low'])

def point(model,seed,step,lineage,metrics,source):
    result=dict(model_key=model,seed=seed,step=step,lineage=lineage,source=str(source),source_sha256=sha(source))
    for name,key in [('updating_failure','paired_success'),('updating_failure_1pp','paired_success_1pp'),('updating_failure_3pp','paired_success_3pp')]:result[name]=invert(metrics[key])
    for name in ['orthogonal_absolute','repeated_absolute']:result[name]={k:metrics[name][k] for k in ['estimate','low','high']}
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tag',default='current');a=parser.parse_args()
    if not a.tag.replace('_','').isalnum():raise ValueError('Invalid output tag')
    points={};sources={}
    original=HERE.parent/'fixed_history/artifacts/incremental_results_20261106/analysis.json'
    d=json.loads(original.read_text());assert d['status']=='complete' and d['n_markets']==316
    for model,m in d['models'].items():
        for system,metrics in m['systems'].items():
            seed=None if system=='base' else int(system[5:]);step=0 if seed is None else 301
            r=point(model,seed,step,'original',metrics,original);points[(model,seed,step,'original')]=r
    # Completed summaries only; pending observations never become zero loss.
    for f in sorted((HERE/'summaries').glob('summary_*.json'),key=lambda f:f.stat().st_mtime_ns):
        for r in json.loads(f.read_text())['points']:
            if r['news_status']!='complete':continue
            key=(r['model_key'],r['seed'],r['step'],r['lineage'])
            points[key]=point(*key,r['news'],f)
    q=HERE.parent/'qwen3_32b_extension_20261107'
    f=q/'interim_20261108/base_summary.json'
    if f.exists():points[('qwen3_32b',None,0,'original')]=point('qwen3_32b',None,0,'original',json.loads(f.read_text())['evidence']['base'],f)
    for f in q.glob('interim_*/*summary.json'):
        d=json.loads(f.read_text())
        if not d.get('checkpoint') or 'interim' not in d.get('evidence',{}):continue
        meta=d['checkpoint'];key=('qwen3_32b',meta['seed'],meta['step'],'interim')
        points[key]=point(*key,d['evidence']['interim'],f)
    rows=sorted(points.values(),key=lambda r:(r['model_key'],r['lineage'],r['seed'] or 0,r['step']))
    out=HERE/'updating_loss';out.mkdir(exist_ok=True)
    payload=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),definition='1 - fraction of all 316 markets with supportive delta > 0 AND opposing delta < 0; zero/invalid fail. Delta subtracts the same checkpoint no-news forecast under identical market history.',interpretation='Descriptive checkpoint trajectories. Lower failure is better; irrelevant/repeated movement is reported separately, with the prespecified 2pp tolerance. No posterior ground truth or composite loss is introduced. Original and replay lineages remain separate. Intermediate observations are absent until completed.',points=rows)
    dest=out/(a.tag+'.json');tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2)+'\n');tmp.replace(dest)
    columns=['model_key','seed','step','lineage']+[f'{name}_{stat}' for name in ['updating_failure','updating_failure_1pp','updating_failure_3pp','orthogonal_absolute','repeated_absolute'] for stat in ['estimate','low','high']]
    with (out/(a.tag+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for r in rows:
            record={k:r[k] for k in columns[:4]}
            for name in ['updating_failure','updating_failure_1pp','updating_failure_3pp','orthogonal_absolute','repeated_absolute']:
                record.update({f'{name}_{k}':v for k,v in r[name].items()})
            writer.writerow(record)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print(json.dumps(dict(status='data_complete_plot_runtime_unavailable',points=len(rows),output=str(dest))));return
    fig,axes=plt.subplots(4,3,figsize=(12,11),squeeze=False)
    names=['updating_failure','orthogonal_absolute','repeated_absolute']
    labels=['Paired updating failure (%)','Irrelevant-news movement (pp)','Repeated-information movement (pp)']
    colors={42:'#2671ad',43:'#db7515',44:'#29924a'}
    for i,model in enumerate(MODELS):
        for j,name in enumerate(names):
            ax=axes[i,j]
            for r in [r for r in rows if r['model_key']==model]:
                v=r[name];seed=r['seed'];marker='*' if seed is None else ('s' if r['lineage']=='replay' else 'o')
                ax.errorbar(r['step'],100*v['estimate'],yerr=[[100*(v['estimate']-v['low'])],[100*(v['high']-v['estimate'])]],fmt=marker,color='black' if seed is None else colors[seed],markersize=7 if seed is None else 4,capsize=2,alpha=.85)
            if j:ax.axhline(2,color='gray',linestyle='--',linewidth=1)
            else:ax.set_ylim(0,100)
            ax.set_xlim(-12,313);ax.set_xlabel('Checkpoint step');ax.set_title(TITLES[i]+' · '+labels[j],fontsize=10);ax.grid(alpha=.18)
    fig.suptitle('Responses to new evidence with market history fixed',fontsize=15)
    fig.text(.5,.025,'Black star: base. Blue/orange/green: seeds 42/43/44. Circles: original/interim; squares: replay.\nPoints only: missing intermediate evaluations are not interpolated. Final checkpoint = 301. Bars: descriptive 95% intervals.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.96));fig.savefig(out/(a.tag+'.png'),dpi=160);fig.savefig(out/(a.tag+'.pdf'));plt.close(fig)
    print(json.dumps(dict(status='complete',points=len(rows),output=str(dest))))

if __name__=='__main__':main()
