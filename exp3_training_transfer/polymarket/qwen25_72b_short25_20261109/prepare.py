"""Download an immutable public snapshot and verify every weight before release."""
import hashlib
import json
import os
from pathlib import Path
import time

# Avoid the transfer route that stalled the earlier large-model preparation.
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'
from huggingface_hub import HfApi, snapshot_download
from config import MODEL_KEY, MODEL_ID, REVISION

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    info = HfApi().model_info(MODEL_ID, revision=REVISION, files_metadata=True, token=False)
    if info.sha != REVISION:
        raise ValueError('Upstream revision mismatch')
    upstream = {f.rfilename: f for f in info.siblings}
    home = REPO / '.runtime/hf_home'
    for attempt in range(1, 4):
        try:
            print(f'Downloading {MODEL_ID}@{REVISION}; attempt {attempt}', flush=True)
            snapshot = Path(snapshot_download(MODEL_ID, revision=REVISION,
                cache_dir=str(home/'hub'), token=False, max_workers=2,
                allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken']))
            break
        except Exception as error:
            print(f'Download attempt {attempt} failed: {type(error).__name__}', flush=True)
            if attempt == 3:
                raise
            time.sleep(10)
    index = json.loads((snapshot/'model.safetensors.index.json').read_text())
    weights = sorted(set(index['weight_map'].values()))
    files = weights + ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors.index.json']
    hashes = {}
    for name in files:
        path = snapshot/name
        if path.stat().st_size != upstream[name].size:
            raise ValueError('Wrong file size: '+name)
        hashes[name] = digest(path)
        if name in weights and (upstream[name].lfs is None or hashes[name] != upstream[name].lfs.sha256):
            raise ValueError('Upstream weight checksum mismatch: '+name)
        print('Verified '+name, flush=True)
    result = dict(model_key=MODEL_KEY, model_id=MODEL_ID, revision=REVISION,
        snapshot=str(snapshot), files_sha256=hashes, upstream_weight_hashes_verified=True)
    target = HERE/'base_manifest.json'
    if target.exists():
        if json.loads(target.read_text()) != result:
            raise ValueError('Existing base manifest differs')
    else:
        with target.open('x') as f:
            json.dump(result, f, indent=2)
    print('Preparation complete', flush=True)


if __name__ == '__main__':
    main()
