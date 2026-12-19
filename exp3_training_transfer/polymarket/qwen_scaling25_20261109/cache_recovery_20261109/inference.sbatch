#!/bin/bash
#SBATCH --partition=mltheory
#SBATCH --account=mltheory
#SBATCH --nodelist=node105
#SBATCH --mem=100G
#SBATCH --cpus-per-task=12
#SBATCH --time=12:00:00
set -euo pipefail
REPO=/n/fs/resemble/social_sim
POLY="$REPO/exp3_training_transfer/polymarket"
RECOVERY="$POLY/qwen_scaling25_20261109/cache_recovery_20261109"
source "$REPO/.runtime/oat_env.sh"
: "${QWEN_SIZE:?}"
: "${SYSTEM_KEY:?}"
case "$QWEN_SIZE" in 14|32) ;; *) exit 2 ;; esac
CAMPAIGN="$POLY/qwen3_${QWEN_SIZE}b_short25_20261109"
export QWEN_INFERENCE_CACHE_ROOT="$(mktemp -d /tmp/qwen-eval.${SLURM_JOB_ID}.XXXXXX)"
export PYTHONPATH="$RECOVERY:$PYTHONPATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$REPO/.runtime/oat_conda/bin/python" - "$RECOVERY" <<'PY'
from pathlib import Path
import hashlib,json,sys
root=Path(sys.argv[1]);m=json.loads((root/'amendment.json').read_text())
for name,digest in m['files_sha256'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
PY
"$REPO/.runtime/oat_conda/bin/python" -u "$CAMPAIGN/extension.py" run --system "$SYSTEM_KEY"
exec "$REPO/.runtime/oat_conda/bin/python" -u "$CAMPAIGN/historical.py" --system "$SYSTEM_KEY"
