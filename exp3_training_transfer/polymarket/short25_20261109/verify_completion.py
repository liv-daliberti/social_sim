"""Require exactly 25 rounds and a valid final adapter before evaluation."""
from pathlib import Path
import argparse,json,re,hashlib

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    text=re.sub(r'\x1b\[[0-9;]*[A-Za-z]','',(root/'train.log').read_text(errors='replace'))
    expected={'misc/global_step':25,'misc/policy_sgd_step':200,'misc/pi_beta_version':25}
    observed={}
    for key,value in expected.items():
        values=re.findall("'"+re.escape(key)+r"':\s*([0-9.]+)",text)
        if not values or float(values[-1])!=value:raise ValueError(f'Wrong final {key}: {values[-3:]}')
        observed[key]=float(values[-1])
    paths={int(f.parent.name.split('_')[-1]):f for f in root.glob('debug_*/saved_models/step_*/adapter_model.safetensors')}
    if set(paths)!={25,26}:raise ValueError('Unexpected saved checkpoints: '+str(paths))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if sha(paths[25])!=sha(paths[26]):raise ValueError('Step25 and final26 weights differ')
    import torch
    from safetensors.torch import load_file
    tensors=load_file(str(paths[26]))
    if not tensors or not all(torch.isfinite(v).all().item() for v in tensors.values()):raise ValueError('Nonfinite weights')
    if not any('lora_B' in k and torch.count_nonzero(v).item() for k,v in tensors.items()):raise ValueError('Empty adapter')
    result=dict(status='complete',training_rounds=25,prompt_presentations=400,sampled_responses=3200,final_step=26,evaluation_step=25,final_adapter=str(paths[26].parent),adapter_sha256=sha(paths[26]),step25_matches_final=True,observed_counters=observed)
    with (root/'completion.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
