#!/bin/bash
set -euo pipefail
cd /n/fs/resemble/social_sim
source .runtime/oat_env.sh
export OMP_NUM_THREADS=2
PY=.runtime/oat_conda/bin/python
H=exp3_training_transfer/polymarket/qwen3_32b_extension_20261107
"$PY" "$H/extension.py" validate
"$PY" - "$H" <<'VERIFY'
from pathlib import Path
import json,hashlib,sys
h=Path(sys.argv[1]);a=json.loads((h/'adapter_format_amendment.json').read_text())
for name,digest in a['files_sha256'].items():
    if hashlib.sha256((h/name).read_bytes()).hexdigest()!=digest:raise ValueError(name)
r=h/'reports/canary_qwen3_32b_seed42_j32143265'
d=json.loads((r/'completion.json').read_text())
if d['status']!='complete' or d['checked_counters']['misc/global_step']!=2:raise ValueError('Canary incomplete')
w=Path(d['final_adapter'])/'adapter_model.safetensors'
if hashlib.sha256(w.read_bytes()).hexdigest()!=d['adapter_sha256']:raise ValueError('Adapter changed')
c=json.loads((w.parent/'serialization_conversion.json').read_text())
if not c['exact_tensor_equality'] or c['target_sha256']!=d['adapter_sha256']:raise ValueError('Invalid conversion')
print('Completed two-round canary and lossless adapter conversion verified')
VERIFY
