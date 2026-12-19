#!/bin/bash
#SBATCH --partition=mltheory
#SBATCH --account=mltheory
#SBATCH --nodelist=node105
#SBATCH --gres=gpu:a5000:2
#SBATCH --mem=100G
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
set -euo pipefail
REPO=/n/fs/resemble/social_sim
CAMPAIGN="$REPO/exp3_training_transfer/polymarket/factual_news_pilot_14b_20261110"
source "$REPO/.runtime/oat_env.sh"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export QWEN_INFERENCE_CACHE_ROOT="$(mktemp -d /tmp/news-pilot.${SLURM_JOB_ID}.XXXXXX)"
export PYTHONPATH="$CAMPAIGN:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
exec "$REPO/.runtime/oat_conda/bin/python" -u "$CAMPAIGN/pilot.py" run --model "${MODEL_SIZE:?}"
