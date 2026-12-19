"""Evaluate a registered item, with original base/final news results reused."""
import argparse,subprocess,sys
from pathlib import Path
import common

def main():
    p=argparse.ArgumentParser();p.add_argument('--item',type=Path,required=True);a=p.parse_args()
    common.check_sources();item,adapter=common.resolve(a.item)
    if adapter:
        import torch
        from safetensors.torch import load_file
        tensors=load_file(str(Path(adapter['path'])/'adapter_model.safetensors'))
        if not tensors or not all(torch.isfinite(v).all().item() for v in tensors.values()):raise ValueError('Nonfinite adapter')
        if not any('lora_B' in k and torch.count_nonzero(v).item() for k,v in tensors.items()):raise ValueError('Empty adapter')
        del tensors
    if item['lineage']=='original' and item['step'] in [0,301]:
        folder=common.FINAL/item['model_key']/item['system']
        done=common.ext.read(folder/'completion.json')
        for name,key in [('responses.jsonl','responses_sha256'),('manifest.json','manifest_sha256')]:
            if common.ext.study.sha(folder/name)!=done[key]:raise ValueError('Existing news outputs changed')
    else:
        subprocess.run([sys.executable,'-u',str(common.HERE/'news.py'),'--item',str(a.item)],check=True)
    out=common.HERE/'results'/item['key']
    subprocess.run([sys.executable,'-u',str(common.HERE/'historical.py'),'--system',item['system'],'--model-key',item['model_key'],'--snapshot',str(a.item),'--out',str(out)],check=True)
    subprocess.run([sys.executable,str(common.HERE/'summarize.py'),'--item',str(a.item)],check=True)

if __name__=='__main__':main()
