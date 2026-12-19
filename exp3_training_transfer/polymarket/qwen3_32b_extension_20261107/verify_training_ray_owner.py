"""Fail closed on incomplete training or invalid final adapter tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def verify_counters(text, rounds):
    text = re.sub(r'\x1b\[[0-9;]*m', '', text)
    result = {}
    # Query counts are summed over ranks; other counters are averaged.
    expected = {'misc/global_step':rounds, 'misc/query_step':rounds*128,
                'misc/policy_sgd_step':rounds*8, 'misc/pi_beta_version':rounds}
    for key, final in expected.items():
        values = [float(x) for x in re.findall("'"+re.escape(key)+r"': ([-0-9.e+]+)", text)]
        if not values or values[-1] != final:
            raise ValueError(f'Incomplete {key}: {values[-1:]}, expected {final}')
        result[key] = values[-1]
    for suffix in ['nan','inf']:
        values = [float(x) for x in re.findall(r"'train/policy_grad_norm_"+suffix+r"': ([-0-9.e+]+)", text)]
        if not values or any(x != 0 for x in values):
            raise ValueError('Missing or nonfinite gradient-norm check: '+suffix)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--presentations',type=int,choices=[32,256,4800],required=True);args=p.parse_args()
    rounds=args.presentations//16;root=args.root
    counters=verify_counters((root/'train.log').read_text(errors='replace'),rounds)
    paths=list(root.glob(f'debug_*/saved_models/step_{rounds+1:05d}/adapter_model.safetensors'))
    if len(paths)!=1:raise ValueError('Expected exactly one final adapter')
    weights=paths[0]
    from safetensors.torch import load_file
    import torch
    tensors=load_file(str(weights),device='cpu')
    if not tensors or not all(torch.isfinite(v).all().item() for v in tensors.values()):
        raise ValueError('Empty or nonfinite adapter')
    b=[v for k,v in tensors.items() if 'lora_B' in k]
    if not b or not any(torch.count_nonzero(v).item() for v in b):
        raise ValueError('Adapter did not learn any nonzero B weights')
    result=dict(status='complete',final_adapter=str(weights.parent.resolve()),
        adapter_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),final_step=rounds+1,
        checked_counters=counters,finite_tensors=len(tensors),nonzero_lora_b=True)
    with (root/'completion.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
