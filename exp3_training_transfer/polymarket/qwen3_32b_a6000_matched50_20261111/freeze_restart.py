"""Freeze local changes while requiring unchanged shared scientific inputs."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'qwen3_32b_matched50_20261109'

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    assert not (HERE/'registration.json').exists()
    prior=json.loads((OLD/'registration.json').read_text())
    shared=[]
    for item in prior['artifacts']:
        path=Path(item['path'])
        if not path.is_relative_to(OLD):
            if digest(path)!=item['sha256']:raise ValueError('Shared input changed: '+str(path))
            shared.append(item)
    local=[p for p in HERE.iterdir() if p.is_file() and (p.suffix in ('.py','.sh','.sbatch') or p.name in ('base_manifest.json','plan.jsonl','PROTOCOL.md'))]
    assert digest(HERE/'plan.jsonl')==digest(OLD/'plan.jsonl')
    assert digest(HERE/'base_manifest.json')==digest(OLD/'base_manifest.json')
    prior.update(created_at=datetime.now(timezone.utc).isoformat(),status='registered_exploratory_a6000_restart',
                 restart_parent=str(OLD),restart_parent_registration_sha256=digest(OLD/'registration.json'),
                 training_hardware='4 x NVIDIA RTX A6000; 2 actor TP ranks + 2 learner ranks',
                 inference_hardware='2 x NVIDIA RTX A6000; TP2',canary_rounds=2,
                 artifacts=shared+[dict(path=str(p),sha256=digest(p)) for p in sorted(local)])
    for name in ['registration.json','manifest.json']:
        with (HERE/name).open('x') as f:json.dump(prior,f,indent=2)
    print('Frozen',len(prior['artifacts']),'artifacts; identical base, data, and evidence plan.')

if __name__=='__main__':main()
