"""Validate exactly 25 rounds, lossless adapter normalization and final equality."""
import argparse, hashlib, json, os
from pathlib import Path
from counters import verify_counters

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);root=p.parse_args().root.resolve()
    counters=verify_counters((root/'train.log').read_text(errors='replace'),25)
    folders={int(f.name.split('_')[-1]):f for f in root.glob('debug_*/saved_models/step_*') if f.is_dir()}
    if set(folders)!={25,26}:raise ValueError('Unexpected checkpoint roster: '+str(folders))
    import torch
    from safetensors.torch import load_file,save_file
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    states={};conversions=[]
    for step,folder in sorted(folders.items()):
        source=folder/'adapter_model.bin';target=folder/'adapter_model.safetensors'
        state=torch.load(source,map_location='cpu',weights_only=True) if source.exists() else load_file(str(target))
        if not state or not all(torch.isfinite(v).all().item() for v in state.values()):raise ValueError('Nonfinite adapter')
        if not any('lora_B' in k and torch.count_nonzero(v).item() for k,v in state.items()):raise ValueError('Untrained adapter')
        if not target.exists():
            tmp=target.with_suffix('.tmp');save_file({k:v.contiguous().clone() for k,v in sorted(state.items())},str(tmp),metadata={'format':'pt'});os.replace(tmp,target)
        saved=load_file(str(target))
        if state.keys()!=saved.keys() or not all(v.dtype==saved[k].dtype and torch.equal(v,saved[k]) for k,v in state.items()):raise ValueError('Lossy serialization')
        states[step]=saved
        conversions.append(dict(step=step,target=str(target),target_sha256=sha(target),source_sha256=sha(source) if source.exists() else None,exact_tensor_equality=True))
    if states[25].keys()!=states[26].keys() or not all(v.dtype==states[26][k].dtype and torch.equal(v,states[26][k]) for k,v in states[25].items()):raise ValueError('Step25/final26 mismatch')
    result=dict(status='complete',training_rounds=25,prompt_presentations=400,sampled_responses=3200,final_step=26,evaluation_step=25,final_adapter=str(folders[26]),adapter_sha256=sha(folders[26]/'adapter_model.safetensors'),step25_matches_final=True,checked_counters=counters,conversions=conversions)
    with (root/'completion.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
