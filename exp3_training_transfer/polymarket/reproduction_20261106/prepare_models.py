"""Restore pinned upstream base snapshots for the November Exp4 replication."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODELS = {
    'qwen3_4b': ('Qwen/Qwen3-4B-Instruct-2507', 'cdbee75f17c01a7cc42f958dc650907174af0554'),
    'qwen3_8b': ('Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218'),
    'llama3_1_8b': ('meta-llama/Llama-3.1-8B-Instruct', '0e9e39f249a16976918f6564b8830bc894c89659'),
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-key', choices=list(MODELS), required=True)
    args = parser.parse_args()
    model, revision = MODELS[args.model_key]
    cache = REPO/'.runtime/hf_home'
    token_path = cache/'token'
    snapshot = Path(snapshot_download(model, revision=revision, cache_dir=str(cache/'hub'),
        token=token_path.read_text().strip() if token_path.exists() else None,
        allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken'],
        max_workers=2))
    index = json.loads((snapshot/'model.safetensors.index.json').read_text())
    files = sorted(set(index['weight_map'].values()))
    hashes = {name:digest(snapshot/name) for name in files}
    for name in ['config.json', 'tokenizer.json', 'tokenizer_config.json']:
        hashes[name] = digest(snapshot/name)
    manifest = dict(model_key=args.model_key, model_id=model, revision=revision,
        snapshot=str(snapshot), files_sha256=hashes,
        provenance='Pinned current upstream revision; all three commits predate original August 2026 training.')
    target = HERE/'manifests'/f'{args.model_key}_base.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise RuntimeError('Refusing to overwrite a different base manifest')
    target.write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(status='verified', model_key=args.model_key, snapshot=str(snapshot))),flush=True)
