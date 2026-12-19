"""Apply the one registered literal date correction and request a fresh review."""
import copy
import json
from pathlib import Path
import materials as m

HERE=Path(__file__).resolve().parent
BASE=HERE/'artifacts'
PARENT=BASE/'gpt54_adjudication_v2_20261106'
OUT=BASE/'gpt54_editorial_311_20261106'
SOURCE=PARENT/'markets/311/generation.response.json'


def main():
    rows,_=m.load_inputs(BASE/'preparation_20261106');row=rows[311]
    cfg=m.read_json(PARENT/'config.json')
    cfg.update(version='fixed_history_editorial_311_v1',max_calls=1,
        editorial_source_sha256=m.sha_bytes(Path(__file__).read_bytes()),
        editorial_amendment_sha256=m.sha_bytes((HERE/'MATERIALS_EDITORIAL_311.md').read_bytes()))
    OUT.mkdir(exist_ok=True)
    if not (OUT/'config.json').exists():m.write_new(OUT/'config.json',cfg)
    elif m.read_json(OUT/'config.json')!=cfg:raise ValueError('Editorial configuration changed')
    d=OUT/'markets/311';original=m.read_json(SOURCE)
    candidate=copy.deepcopy(original['parsed'])
    paths=[['supportive'],['opposing'],['private_rationales','supportive'],['private_rationales','opposing']]
    patch=dict(kind='registered_literal_date_correction_311',task_id=row['task_id'],
        source_response_path=str(SOURCE.resolve()),source_response_sha256=m.sha_bytes(SOURCE.read_bytes()),
        old='late-February',new='February 19',paths=paths,
        editor='AI assistant in the current conversation; not a human editor',
        amendment_sha256=cfg['editorial_amendment_sha256'])
    for path in paths:
        target=candidate
        for key in path[:-1]:target=target[key]
        if target[path[-1]].count(patch['old'])!=1:raise ValueError('Unexpected source text')
        target[path[-1]]=target[path[-1]].replace(patch['old'],patch['new'],1)
    for name,obj in [('editorial_patch.json',patch),('candidate.json',candidate)]:
        if not (d/name).exists():m.write_new(d/name,obj)
        elif m.read_json(d/name)!=obj:raise ValueError('Edited candidate changed')
    payload,mapping=m.review_payload(row,candidate,5)
    if not (d/'review_mapping.json').exists():m.write_new(d/'review_mapping.json',mapping)
    system=(PARENT/'review_prompt.txt').read_text()
    client=m.Client(cfg,Path('/tmp/social_sim_gpt54_20261106.key').read_text().strip())
    review=client.call(d,'review',system,payload,m.REVIEW_SCHEMA)
    issues=m.review_issues(candidate,review,mapping)
    if issues:
        m.write_new(d/'issues.json',issues)
        print(json.dumps(dict(status='unresolved',issues=issues)))
        return
    packet=m.packet(row,candidate,review,mapping,cfg['model'],5,
        'AI-only fresh blinded review after registered AI-authored literal date correction; original draft, edit, and review: '+str(d.resolve()))
    if not (d/'accepted.json').exists():m.write_new(d/'accepted.json',packet)
    elif m.read_json(d/'accepted.json')!=packet:raise ValueError('Accepted packet changed')
    print(json.dumps(dict(index=311,status='accepted',editorial_change='late-February -> February 19')))


if __name__=='__main__':main()
