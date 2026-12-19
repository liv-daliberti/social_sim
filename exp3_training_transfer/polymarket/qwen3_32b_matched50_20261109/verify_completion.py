"""Require a complete 50-round trajectory with intact paired checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from counters import verify_counters


def verify(root):
    root=Path(root).resolve()
    checked=verify_counters((root/'train.log').read_text(errors='replace'),50)
    folders={int(f.name.split('_')[-1]):f for f in root.glob('debug_*/saved_models/step_*') if f.is_dir()}
    if set(folders)!={25,50,51}:raise ValueError('Unexpected checkpoint roster: '+str(folders))
    import torch
    from safetensors.torch import load_file,save_file
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    states={};checkpoints={};conversions=[]
    for step,folder in sorted(folders.items()):
        source=folder/'adapter_model.bin';target=folder/'adapter_model.safetensors'
        state=torch.load(source,map_location='cpu',weights_only=True) if source.exists() else load_file(str(target))
        if not state or not all(torch.isfinite(v).all().item() for v in state.values()):raise ValueError('Nonfinite adapter')
        if not any('lora_B' in k and torch.count_nonzero(v).item() for k,v in state.items()):raise ValueError('Untrained adapter')
        if not target.exists():
            tmp=target.with_suffix('.tmp')
            save_file({k:v.contiguous().clone() for k,v in sorted(state.items())},str(tmp),metadata={'format':'pt'})
            os.replace(tmp,target)
        saved=load_file(str(target))
        if state.keys()!=saved.keys() or not all(v.dtype==saved[k].dtype and torch.equal(v,saved[k]) for k,v in state.items()):raise ValueError('Lossy serialization')
        states[step]=saved
        checkpoints[str(step)]={'path':str(folder),'sha256':sha(target),'trajectory_step':step}
        conversions.append(dict(step=step,target=str(target),target_sha256=sha(target),source_sha256=sha(source) if source.exists() else None,exact_tensor_equality=True))
    if states[50].keys()!=states[51].keys() or not all(v.dtype==states[51][k].dtype and torch.equal(v,states[51][k]) for k,v in states[50].items()):raise ValueError('Step50/final51 mismatch')
    if states[25].keys()!=states[50].keys():raise ValueError('Checkpoint architecture changed')
    return dict(status='complete',lineage='fresh_uninterrupted_50',training_rounds=50,
        prompt_presentations=800,sampled_responses=6400,final_step=51,evaluation_steps=[25,50],
        final_adapter=str(folders[51]),adapter_sha256=checkpoints['51']['sha256'],
        step50_matches_final=True,step25_equals_step50=all(torch.equal(v,states[50][k]) for k,v in states[25].items()),
        checkpoints=checkpoints,checked_counters=checked,conversions=conversions)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    root=parser.parse_args().root
    result=verify(root)
    with (root/'completion.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
