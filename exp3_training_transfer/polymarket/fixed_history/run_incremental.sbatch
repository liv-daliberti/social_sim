#!/bin/bash
#SBATCH --partition=mltheory
#SBATCH --account=mltheory
#SBATCH --nodelist=node105
#SBATCH --gres=gpu:a5000:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
set -euo pipefail
REPO=/n/fs/resemble/social_sim
source "$REPO/.runtime/oat_env.sh"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${MODEL_KEY:?}" "${SYSTEM_KEY:?}"
STUDY="$REPO/exp3_training_transfer/polymarket/fixed_history"
exec "$REPO/.runtime/oat_conda/bin/python" -u "$STUDY/incremental.py" run \
 --plan "$STUDY/artifacts/frozen_incremental_20261106" \
 --model-key "$MODEL_KEY" --system "$SYSTEM_KEY" \
 --out "$STUDY/artifacts/incremental_results_20261106/$MODEL_KEY/$SYSTEM_KEY"
