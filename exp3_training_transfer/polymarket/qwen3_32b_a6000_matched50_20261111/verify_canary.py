"""Gate full runs on a finite, exactly two-round hardware canary."""
import argparse
import json
from pathlib import Path
from counters import verify_counters

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);root=p.parse_args().root
    counters=verify_counters((root/'train.log').read_text(errors='replace'),2)
    folders={int(f.name.split('_')[-1]):f for f in root.glob('debug_*/saved_models/step_*') if f.is_dir()}
    if set(folders)!={2,3}:raise ValueError('Canary checkpoints mismatch: '+repr(folders))
    import torch
    states={k:torch.load(f/'adapter_model.bin',map_location='cpu',weights_only=True) for k,f in folders.items()}
    for state in states.values():
        if not state or not all(torch.isfinite(v).all().item() for v in state.values()):raise ValueError('Nonfinite weights')
        if not any('lora_B' in k and torch.count_nonzero(v).item() for k,v in state.items()):raise ValueError('No learned update')
    if states[2].keys()!=states[3].keys() or not all(torch.equal(v,states[3][k]) for k,v in states[2].items()):
        raise ValueError('Final canary checkpoint mismatch')
    result=dict(status='pass',training_rounds=2,checked_counters=counters,role='hardware validation only; full runs start from base')
    with (root/'completion.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
