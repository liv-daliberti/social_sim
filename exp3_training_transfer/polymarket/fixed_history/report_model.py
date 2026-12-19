"""Report a completed model family while other planned families keep running."""
import argparse
from pathlib import Path
import json
import incremental as inc
import analyze
import study


def report(directory,results,key,out):
    plan,m=inc.load(directory);spec=m['roster'][key];records=[];sources={};coverage={}
    for system in study.SYSTEMS:
        root=Path(results)/key/system
        meta=inc.read(root/'manifest.json');done=inc.read(root/'completion.json')
        if (meta['model_key']!=key or meta['system']!=system
                or meta['plan_manifest_sha256']!=study.sha(Path(directory)/'manifest.json')
                or meta['decoding']!=study.DECODING or meta['execution']!=inc.EXECUTION
                or meta['checkpoint']!=inc.resolve_adapter(spec,key,system)
                or meta['base_manifest_sha256']!=spec['base']['sha256']):
            raise ValueError('System provenance mismatch')
        if (done['status']!='complete' or done['responses_sha256']!=study.sha(root/'responses.jsonl')
                or done['manifest_sha256']!=study.sha(root/'manifest.json')):
            raise ValueError('Completed outputs changed')
        rows=study.read_jsonl(root/'responses.jsonl')
        if len(inc.validate_records(rows,plan,system,meta['rendered_prompt_hashes']))!=len(plan):
            raise ValueError('Incomplete system coverage')
        records.extend(rows)
        sources[system]={name:inc.artifact(root/name) for name in ['manifest.json','completion.json','responses.jsonl']}
        coverage[system]=dict(total_draws=sum(len(r['draws']) for r in rows),
            valid_draws=sum(v is not None for r in rows for v in r['draws']),
            complete_branch_predictions=sum(r['probability'] is not None for r in rows))
    result=analyze.analyze(plan,{key:records})
    result['models']={key:result['models'][key]}
    result.update(status='complete_model_family_partial_study',reported_at=inc.now(),model_key=key,
        protocol_version=inc.VERSION,scientific_protocol=m['scientific_protocol'],
        checkpoint_lineage=m['checkpoint_lineage'],n_source_markets=m['n_source_markets'],n_excluded=m['n_excluded'],
        plan_manifest=inc.artifact(Path(directory)/'manifest.json'),analyzer=inc.artifact(Path(analyze.__file__)),
        reporting_script=inc.artifact(Path(__file__)),sources=sources,parse_coverage=coverage,
        note='Only this fully completed model family is reported. All planned families remain in the study. Original three-family primary interval adjustment is retained.')
    study.write_new(out,result)
    display=result['models'][key].copy();display.pop('per_market')
    print(json.dumps(dict(n_markets=result['n_markets'],n_families=result['n_families'],parse_coverage=coverage,summary=display),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--results',type=Path,required=True)
    p.add_argument('--model-key',choices=list(study.REPORTS),required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report(a.plan,a.results,a.model_key,a.out)
