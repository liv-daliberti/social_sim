"""Validate AI-review receipts and assemble a complete eligible material release."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path

import materials
import study


def verified_packet(directory, row, campaign):
    packet=json.loads((directory/'accepted.json').read_text())
    attempt=packet['review']['attempt']
    receipts=directory/f'attempt_{attempt}' if (directory/f'attempt_{attempt}').is_dir() else directory
    source_files=[]
    patch_path=receipts/'editorial_patch.json'
    if patch_path.exists():
        patch=json.loads(patch_path.read_text())
        source=Path(patch['source_response_path'])
        if (patch.get('kind')!='registered_literal_date_correction_311'
                or patch.get('task_id')!=row['task_id'] or directory.name!='311'
                or patch.get('old')!='late-February' or patch.get('new')!='February 19'
                or patch.get('paths')!=[['supportive'],['opposing'],['private_rationales','supportive'],['private_rationales','opposing']]
                or study.sha(source)!=patch.get('source_response_sha256')):
            raise ValueError('Unregistered or changed editorial correction')
        gen=json.loads(source.read_text())
        candidate=copy.deepcopy(gen['parsed'])
        for path in patch['paths']:
            target=candidate
            for key in path[:-1]:target=target[key]
            if target[path[-1]].count(patch['old'])!=1:raise ValueError('Editorial source text changed')
            target[path[-1]]=target[path[-1]].replace(patch['old'],patch['new'],1)
        if json.loads((receipts/'candidate.json').read_text())!=candidate:
            raise ValueError('Candidate differs from registered literal edit')
        generation_request=source.with_name('generation.request.json')
        source_files.extend([source,generation_request])
    else:
        gen=json.loads((receipts/'generation.response.json').read_text())
        candidate=gen['parsed']
        generation_request=receipts/'generation.request.json'
    review=json.loads((receipts/'review.response.json').read_text())
    if gen.get('status')!='completed' or review.get('status')!='completed':
        raise ValueError('Accepted packet lacks completed generation/review')
    for response in (gen,review):
        if json.loads(response['raw'])!=response['parsed']:
            raise ValueError('Parsed response differs from saved raw response')
    payload,mapping=materials.review_payload(row,candidate,attempt)
    if json.loads((receipts/'review_mapping.json').read_text())!=mapping:
        raise ValueError('Review label mapping changed')
    request=json.loads((receipts/'review.request.json').read_text())['body']
    gen_request=json.loads(generation_request.read_text())['body']
    if request['input'][1]['content']!=materials.canonical(payload):
        raise ValueError('Review did not use the exact label-blinded payload')
    cfg=json.loads((campaign/'config.json').read_text())
    for response in (gen,review):
        if response.get('returned_model') != cfg['model']:
            raise ValueError('Provider returned a different model; explicit provenance review required')
    for body in (request,gen_request):
        if body.get('tools')!=[] or body.get('model')!=cfg['model']:
            raise ValueError('Unexpected API model or enabled tools')
    regenerated=materials.packet(row,candidate,review['parsed'],mapping,cfg['model'],attempt,
        packet['review']['provenance'])
    if regenerated!=packet:
        raise ValueError('Accepted packet does not match its review receipts')
    source_files += [directory/'accepted.json',campaign/'config.json']+list(receipts.glob('*.json'))
    return packet,{str(p.resolve()):study.sha(p) for p in source_files}


def assemble(campaigns,exclusions_path):
    blinded,_=materials.load_inputs(study.HERE/'artifacts/preparation_20261106')
    exclusions=json.loads(Path(exclusions_path).read_text())
    eligible=study.eligible_rows(blinded,exclusions)
    eligible_ids={r['task_id'] for r in eligible}
    packets={};receipts={}
    for campaign in campaigns:
        for path in sorted(campaign.glob('markets/*/accepted.json')):
            index=int(path.parent.name);row=blinded[index]
            if row['task_id'] not in eligible_ids:
                continue
            if row['task_id'] in packets:
                raise ValueError('Duplicate accepted material across campaigns')
            packet,hashes=verified_packet(path.parent,row,campaign)
            packets[row['task_id']]=packet;receipts.update(hashes)
    missing=[r['task_id'] for r in eligible if r['task_id'] not in packets]
    if missing:
        return dict(status='incomplete',n_source=len(blinded),n_excluded=len(exclusions['excluded']),
                    n_eligible=len(eligible),n_accepted=len(packets),missing_task_ids=missing),None,None,None
    ordered=[packets[r['task_id']] for r in eligible]
    study.validate_packets(eligible,ordered)
    rows,source=study.validate_holdout()
    rows=study.eligible_rows(rows,exclusions)
    if [study.generation_input(r) for r in rows]!=[
            {k:r[k] for k in ('task_id','question','rules','decision_ts','input')} for r in eligible]:
        raise ValueError('Prepared blinded contexts differ from current source')
    plan=study.make_plan(rows,ordered)
    meta=dict(status='materials_complete_checkpoint_binding_pending',protocol_version=study.FILTERED_VERSION,
        n_source=len(blinded),n_excluded=len(exclusions['excluded']),n_eligible=len(eligible),
        n_reports=len(ordered)*3,n_prompts=len(plan),planned_forecasts=len(plan)*12*5,
        human_review=False,target_model_intervention_outputs_used=False,
        review_method='AI-only; separate stateless label-blinded review; bounded documented adjudication',
        campaigns=[str(p.resolve()) for p in campaigns],receipt_sha256=receipts,
        editorial_corrections=[p for p in receipts if p.endswith('/editorial_patch.json')],
        exclusions_sha256=study.sha(exclusions_path),source_holdout_sha256=source['hashes']['test_tasks_sha256'],
        compiler_sha256=study.sha(study.HERE/'study.py'),assembler_sha256=study.sha(Path(__file__)),
        protocol_sha256=study.sha(study.HERE/'PROTOCOL.md'))
    return meta,ordered,plan,exclusions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,action='append',required=True)
    parser.add_argument('--exclusions',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    meta,packets,plan,exclusions=assemble(args.campaign,args.exclusions)
    print(json.dumps({k:v for k,v in meta.items() if k not in ('receipt_sha256','missing_task_ids')},indent=2))
    if packets is None:raise SystemExit(1)
    if args.dry_run:return
    if args.out.exists():raise FileExistsError('Release directory already exists')
    args.out.mkdir(parents=True)
    study.write_new(args.out/'reviewed_packets.jsonl',packets,lines=True)
    study.write_new(args.out/'plan_preview.jsonl',plan,lines=True)
    study.write_new(args.out/'exclusions.json',exclusions)
    meta['packets_sha256']=study.sha(args.out/'reviewed_packets.jsonl')
    meta['plan_preview_sha256']=study.sha(args.out/'plan_preview.jsonl')
    study.write_new(args.out/'materials_manifest.json',meta)


if __name__=='__main__':main()
