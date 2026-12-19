"""One explicitly documented material-adjudication round per eligible market."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
CLARIFICATION='''
Interpret the binary question as the indicator of the named outcome in the
parent market. Another winner, including a parent-market category called Other,
means NO to that named outcome; this alone is not a three-valued binary-contract
defect. Do not use this clarification to dismiss actual contradictions or an
already settled original context. Keep that original context unchanged.
For an unchanged control, require no MATERIAL outcome connection. Reject a
concrete relevant causal pathway grounded in the report/context; arbitrary
remote speculation alone is not sufficient. Avoid current candidate workload,
political communication, campaign resources, and election operations. Private
technical observations about historical objects can be topical and disconnected;
judge the actual text. All existing validity checks still apply.
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--eligibility',type=Path,required=True)
    parser.add_argument('--key-file',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--max-output-tokens',type=int,default=4096)
    args=parser.parse_args()
    if not 1<=args.workers<=4:parser.error('workers must be 1..4')
    if not 4096<=args.max_output_tokens<=8192:parser.error('output-token bound must be 4096..8192')
    source=args.parent/'source_snapshot/materials.py'
    spec=importlib.util.spec_from_file_location('frozen_materials',source)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    rows,input_hash=m.load_inputs(HERE/'artifacts/preparation_20261106')
    parent=m.read_json(args.parent/'config.json')
    if parent['input_sha256']!=input_hash:raise ValueError('Parent input mismatch')
    eligibility=m.read_json(args.eligibility)
    if not eligibility or len({e['index'] for e in eligibility})!=len(eligibility):raise ValueError('Duplicate or empty eligibility set')
    cfg=dict(parent)
    cfg['max_output_tokens']=args.max_output_tokens
    cfg.update(version='fixed_history_ai_adjudication_v1',max_attempts=1,max_calls=636,
        parent_config_sha256=m.sha_bytes((args.parent/'config.json').read_bytes()),
        parent_campaign=str(args.parent.resolve()),
        repair_source_sha256=m.sha_bytes(Path(__file__).read_bytes()),
        amendment_sha256=m.sha_bytes((HERE/'MATERIALS_ADJUDICATION.md').read_bytes()),
        generator_sha256=m.sha_obj(m.GENERATOR+CLARIFICATION),reviewer_sha256=m.sha_obj(m.REVIEWER+CLARIFICATION))
    cfg.pop('selected_indices',None)
    args.out.mkdir(parents=True,exist_ok=True)
    path=args.out/'config.json'
    if path.exists():
        if m.read_json(path)!=cfg:raise ValueError('Adjudication configuration changed')
    else:m.write_new(path,cfg)
    for name,text in [('generation_prompt.txt',m.GENERATOR+CLARIFICATION),('review_prompt.txt',m.REVIEWER+CLARIFICATION),
                      ('MATERIALS_ADJUDICATION.md',(HERE/'MATERIALS_ADJUDICATION.md').read_text()),('repair_materials.py',Path(__file__).read_text())]:
        path=args.out/name
        if not path.exists():
            with path.open('x') as f:f.write(text)
    client=m.Client(cfg,args.key_file.read_text().strip())

    def work(e):
        i=e['index']
        if type(i)is not int or not 0<=i<len(rows) or not e.get('reason') or e.get('context_usable') is not True:
            raise ValueError('Eligibility requires index, assessment, and usable-context decision')
        old=args.parent/'markets'/f'{i:03d}'
        if (old/'accepted.json').exists():raise ValueError('Do not replace accepted parent materials')
        exhausted=(old/'attempt_3/issues.json').exists()
        failures=[f for f in old.glob('attempt_*/*.response.json') if m.read_json(f).get('status')!='completed']
        if not exhausted and not failures:raise ValueError('Initial review not finished or failed')
        d=args.out/'markets'/f'{i:03d}'
        record=dict(**e,task_id=rows[i]['task_id'],method='AI author assessment; no human review',
            source_files={str(f.relative_to(args.parent)):m.sha_bytes(f.read_bytes()) for f in old.glob('attempt_*/*.json')})
        path=d/'eligibility.json'
        if path.exists():
            if m.read_json(path)!=record:raise ValueError('Eligibility changed')
        else:m.write_new(path,record)
        candidates=[m.read_json(f) for f in sorted(old.glob('attempt_*/generation.response.json'))]
        previous=next((x['parsed'] for x in reversed(candidates) if x.get('status')=='completed'),None)
        issuefiles=sorted(old.glob('attempt_*/issues.json'))
        feedback=m.read_json(issuefiles[-1]) if issuefiles else []
        feedback=feedback+['AI author adjudication: '+e['reason']]
        candidate=client.call(d,'generation',m.GENERATOR+CLARIFICATION,m.generation_payload(rows[i],previous,feedback),m.GEN_SCHEMA)
        payload,mapping=m.review_payload(rows[i],candidate,4)
        path=d/'review_mapping.json'
        if not path.exists():m.write_new(path,mapping)
        review=client.call(d,'review',m.REVIEWER+CLARIFICATION,payload,m.REVIEW_SCHEMA)
        issues=m.review_issues(candidate,review,mapping)
        if issues:
            path=d/'issues.json'
            if not path.exists():m.write_new(path,issues)
            return dict(index=i,status='unresolved',issues=issues)
        result=m.packet(rows[i],candidate,review,mapping,cfg['model'],4,
            'AI-only, bounded adjudication after preserved initial campaign; calls and label permutation: '+str(d.resolve()))
        path=d/'accepted.json'
        if path.exists():
            if m.read_json(path)!=result:raise ValueError('Accepted record changed')
        else:m.write_new(path,result)
        return dict(index=i,status='accepted')

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(work,e):e['index'] for e in eligibility}
        for future in as_completed(futures):
            try:result=future.result()
            except Exception as exc:result=dict(index=futures[future],status='error',error=str(exc))
            print(json.dumps(result),flush=True)


if __name__=='__main__':main()
