#!/bin/bash
#SBATCH --partition=mltheory
#SBATCH --account=mltheory
#SBATCH --nodelist=node105
#SBATCH --gres=gpu:a5000:8
#SBATCH --mem=280G
#SBATCH --cpus-per-task=24
#SBATCH --time=12:00:00
set -euo pipefail
REPO=/n/fs/resemble/social_sim
source "$REPO/.runtime/oat_env.sh"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${SYSTEM_KEY:?}"
"$REPO/.runtime/oat_conda/bin/python" -u "$REPO/exp3_training_transfer/polymarket/qwen25_72b_extension_20261107/extension.py" run --system "$SYSTEM_KEY"
exec "$REPO/.runtime/oat_conda/bin/python" -u "$REPO/exp3_training_transfer/polymarket/qwen25_72b_extension_20261107/historical.py" --system "$SYSTEM_KEY"
