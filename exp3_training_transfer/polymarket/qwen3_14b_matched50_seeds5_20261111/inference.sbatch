#!/bin/bash
#SBATCH --partition=mltheory
#SBATCH --account=mltheory
#SBATCH --nodelist=node105
#SBATCH --gres=gpu:a5000:2
#SBATCH --mem=100G
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
set -euo pipefail
REPO=/n/fs/resemble/social_sim
source "$REPO/.runtime/oat_env.sh"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${SYSTEM_KEY:?}"
CAMPAIGN="$REPO/exp3_training_transfer/polymarket/qwen3_14b_matched50_seeds5_20261111"
export QWEN_INFERENCE_CACHE_ROOT="$(mktemp -d /tmp/q50-eval.${SLURM_JOB_ID}.XXXXXX)"
export PYTHONPATH="$CAMPAIGN:$PYTHONPATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
"$REPO/.runtime/oat_conda/bin/python" -u "$REPO/exp3_training_transfer/polymarket/qwen3_14b_matched50_seeds5_20261111/extension.py" run --system "$SYSTEM_KEY"
exec "$REPO/.runtime/oat_conda/bin/python" -u "$REPO/exp3_training_transfer/polymarket/qwen3_14b_matched50_seeds5_20261111/historical.py" --system "$SYSTEM_KEY"
