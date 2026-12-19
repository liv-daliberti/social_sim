"""One report for the fixed four-model, three-seed, 25-round roster."""
from pathlib import Path
import hashlib,json,sys
HERE=Path(__file__).resolve().parent
POLY=HERE.parent
sys.path.insert(0,str(POLY/'short25_20261109'))
import common
import importlib.util
_spec=importlib.util.spec_from_file_location('short25_summarizer',POLY/'short25_20261109/summarize.py')
short_summary=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(short_summary)
import analyze

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def artifact(p):return dict(path=str(p),sha256=sha(p))

def main():
    roster=read(HERE/'roster.json')
    for f,h in roster['source_hashes'].items():
        if sha(f)!=h:raise ValueError('Changed reporting source: '+f)
    common.check_sources();plan,_=common.ext.load(common.DESIGN)
    models={};sources={};records={}
    small=read(POLY/'short25_20261109/summaries/summary_qwen_32174980.json')
    for model in ('qwen3_4b','qwen3_8b'):
        base_folder=common.FINAL/model/'base'
        base=short_summary.checked_news(base_folder,plan)
        if base is None:raise ValueError('Missing base evaluation')
        base_meta=base[1];records[model]=common.ext.study.read_jsonl(base_folder/'responses.jsonl')
        sources[model]=[artifact(base_folder/'completion.json')]
        for seed in (42,43,44):
            f=common.HERE/'items'/f'short25_{model}_seed{seed}_step025.json'
            item,checkpoint=common.resolve(f)
            done=read(Path(item['training_root'])/'completion.json')
            if done.get('training_rounds')!=25 or not done.get('step25_matches_final'):raise ValueError('Wrong training budget')
            folder=common.HERE/'results'/item['key'];news=short_summary.checked_news(folder,plan)
            if news is None:raise ValueError('Missing short evaluation')
            meta=news[1]
            if meta['checkpoint']!=checkpoint:raise ValueError('Checkpoint provenance mismatch')
            for key in ('rendered_prompt_hashes','decoding','execution','base_file_hashes'):
                if meta[key]!=base_meta[key]:raise ValueError('Base/post conditions differ')
            records[model]+=common.ext.study.read_jsonl(folder/'responses.jsonl')
            sources[model].append(artifact(folder/'completion.json'))
    analyze.REPORTS=('qwen3_4b','qwen3_8b')
    models.update(analyze.analyze(plan,records)['models'])
    historical={}
    for model in models:
        pts=[x for x in small['points'] if x['model_key']==model and (x['lineage']=='short25' or x['system']=='base')]
        if len(pts)!=4 or {x['system'] for x in pts}!=set(common.ext.study.SYSTEMS):raise ValueError('Wrong small historical roster')
        if any(x['historical_status']!='complete' for x in pts):raise ValueError('Historical evaluation incomplete')
        historical[model]={x['system']:x['historical'] for x in pts}
    sources['small_historical_summary']=artifact(POLY/'short25_20261109/summaries/summary_qwen_32174980.json')
    for size in (14,32):
        key=f'qwen3_{size}b';folder=POLY/f'qwen3_{size}b_short25_20261109'
        registration=read(folder/'registration.json')
        if registration['training_rounds']!=25:raise ValueError('Wrong large-model budget')
        for f in registration['artifacts']:
            if sha(f['path'])!=f['sha256']:raise ValueError('Changed campaign source')
        report=read(folder/'results/analysis.json')
        if report['registration']!=artifact(folder/'registration.json'):raise ValueError('Wrong campaign registration')
        if report['models'][key]['n_recorded_branches']!=6320:raise ValueError('Incomplete evidence results')
        for system in common.ext.study.SYSTEMS:
            target=folder/'results'/system
            if report['sources'][system]!=artifact(target/'completion.json'):raise ValueError('Changed evaluation receipt')
            done=read(target/'completion.json');meta=read(target/'manifest.json')
            if done['responses_sha256']!=sha(target/'responses.jsonl') or done['manifest_sha256']!=sha(target/'manifest.json'):raise ValueError('Changed output')
            if system!='base' and meta['checkpoint']['training_rounds']!=25:raise ValueError('Wrong evaluation checkpoint')
        models[key]=report['models'][key];historical[key]=report['historical'];sources[key]=artifact(folder/'results/analysis.json')
    for model in models.values():
        # Preserve descriptive 95% intervals; do not reuse a three-model multiplicity label for four models.
        model['comparisons']['paired_success'].pop('trained_minus_base_familywise',None)
    result=dict(status='complete_exploratory',models=models,historical=historical,sources=sources,roster=artifact(HERE/'roster.json'),training_rounds=25,seeds=[42,43,44],note='Four Qwen3 sizes only. Completed 4B/8B reused; fresh 14B/32B from original weights. Exploratory family-bootstrap 95% intervals, conditional on the three seeds, with no four-model or sequential-look adjustment. Templates and hardware topology differ by model; see roster.')
    with (HERE/'results.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v['comparisons']['paired_success'] for k,v in models.items()},indent=2))
if __name__=='__main__':main()
