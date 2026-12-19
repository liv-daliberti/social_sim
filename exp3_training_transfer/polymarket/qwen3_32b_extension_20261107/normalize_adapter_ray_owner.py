"""Losslessly normalize the locally trained final adapter, preserving its source."""
import argparse
import hashlib
import json
from pathlib import Path
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--presentations', type=int, choices=[32, 256, 4800], required=True)
    args = p.parse_args()
    from verify_training import verify_counters
    verify_counters((args.root / 'train.log').read_text(errors='replace'), args.presentations // 16)
    paths = list(args.root.glob(f'debug_*/saved_models/step_{args.presentations // 16 + 1:05d}'))
    if len(paths) != 1:
        raise ValueError('Expected exactly one final checkpoint directory')
    folder = paths[0]
    source = folder / 'adapter_model.bin'
    target = folder / 'adapter_model.safetensors'
    if not source.exists():
        if target.exists():
            return
        raise ValueError('No final adapter weights')
    import torch
    from safetensors.torch import save_file, load_file
    tensors = torch.load(source, map_location='cpu', weights_only=True)
    if not isinstance(tensors, dict) or not tensors:
        raise ValueError('Expected nonempty tensor state dict')
    if not all(isinstance(v, torch.Tensor) and torch.isfinite(v).all().item() for v in tensors.values()):
        raise ValueError('Invalid or nonfinite source tensors')
    if not any('lora_B' in k and torch.count_nonzero(v).item() for k, v in tensors.items()):
        raise ValueError('No learned nonzero B weights')
    temporary = target.with_suffix('.safetensors.tmp')
    destination = target if target.exists() else temporary
    if destination == temporary:
        save_file({k: v.contiguous().clone() for k, v in tensors.items()}, str(temporary), metadata={'format': 'pt'})
    restored = load_file(str(destination))
    if tensors.keys() != restored.keys() or not all(
        v.dtype == restored[k].dtype and v.shape == restored[k].shape and torch.equal(v, restored[k])
        for k, v in tensors.items()
    ):
        raise ValueError('Serialization changed tensor values, shapes, or dtypes')
    if destination == temporary:
        os.replace(temporary, target)
    record = dict(source=str(source.resolve()), target=str(target.resolve()),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  target_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                  tensor_count=len(tensors), exact_tensor_equality=True)
    receipt = folder / 'serialization_conversion.json'
    if receipt.exists():
        if json.loads(receipt.read_text()) != record:
            raise ValueError('Conversion receipt changed')
    else:
        with receipt.open('x') as f:
            json.dump(record, f, indent=2)
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
