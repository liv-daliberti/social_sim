"""Download and verify the user-selected, pinned Llama 3.3 base."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
MODEL='meta-llama/Llama-3.3-70B-Instruct'
REVISION='6f6073b423013f6a7d4d9f39144961bfbfbc386b'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

if __name__=='__main__':
    home=REPO/'.runtime/hf_home';token=home/'token'
    print('Downloading pinned '+MODEL+' '+REVISION,flush=True)
    snapshot=Path(snapshot_download(MODEL,revision=REVISION,cache_dir=str(home/'hub'),
        token=token.read_text().strip() if token.exists() else None,
        allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.tiktoken'],max_workers=2))
    index=json.loads((snapshot/'model.safetensors.index.json').read_text())
    files=sorted(set(index['weight_map'].values()))+['config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json']
    hashes={}
    for name in files:
        hashes[name]=digest(snapshot/name);print('Verified '+name,flush=True)
    result=dict(model_key='llama3_3_70b',model_id=MODEL,revision=REVISION,snapshot=str(snapshot),files_sha256=hashes)
    with (HERE/'base_manifest.json').open('x') as f:json.dump(result,f,indent=2)
    print('Preparation complete',flush=True)
