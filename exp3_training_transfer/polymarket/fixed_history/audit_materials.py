"""Summarize material-generation artifacts without reading task outcomes."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def audit(campaign, preparation):
    campaign, preparation = Path(campaign), Path(preparation)
    source = preparation/'generation_inputs.jsonl'
    blob = source.read_bytes()
    if hashlib.sha256(blob).hexdigest() != read(campaign/'config.json')['input_sha256']:
        raise ValueError('Input hash mismatch')
    rows = [json.loads(s) for s in blob.decode().splitlines() if s.strip()]
    entries, usage, response_counts, rounds = [], Counter(), Counter(), Counter()
    for index, row in enumerate(rows):
        directory = campaign/'markets'/f'{index:03d}'
        accepted = directory/'accepted.json'
        responses = sorted(directory.glob('attempt_*/*.response.json'))
        api_errors = []
        for path in responses:
            d=read(path); response_counts[d.get('status','unknown')]+=1
            for key in ('input_tokens','output_tokens','total_tokens'):
                usage[key]+=(d.get('usage') or {}).get(key,0)
            if d.get('status')!='completed':
                api_errors.append(dict(path=str(path),status=d.get('status'),http_status=d.get('http_status'),error_type=d.get('error_type')))
        issues_files=sorted(directory.glob('attempt_*/issues.json'))
        issues=read(issues_files[-1]) if issues_files else []
        if accepted.exists():
            packet=read(accepted)
            if packet['task_id'] != row['task_id']:
                raise ValueError('Packet does not match source index')
            status='accepted';rounds[packet['review']['attempt']]+=1
            issues=[]
        elif api_errors:
            status='api_failure'
        elif (directory/'attempt_3/issues.json').exists():
            status='review_exhausted'
        elif directory.exists():
            status='in_progress'
        else:
            status='not_started'
        entries.append(dict(index=index,task_id=row['task_id'],question=row['question'],
            status=status,latest_issues=issues,api_errors=api_errors,
            accepted_packet=str(accepted) if accepted.exists() else None))
    counts=Counter(e['status'] for e in entries)
    return dict(checked_at=datetime.now(timezone.utc).isoformat(),campaign=str(campaign.resolve()),
        planned=len(rows),counts=dict(counts),accepted_reports=counts['accepted']*3,
        accepted_by_round=dict(rounds),response_counts=dict(response_counts),usage=dict(usage),
        human_review=False,entries=entries)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign',type=Path)
    parser.add_argument('--preparation',type=Path,default=Path(__file__).parent/'artifacts/preparation_20261106')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result=audit(args.campaign,args.preparation)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False)
    print(json.dumps({k:v for k,v in result.items() if k!='entries'},indent=2))


if __name__=='__main__':main()
