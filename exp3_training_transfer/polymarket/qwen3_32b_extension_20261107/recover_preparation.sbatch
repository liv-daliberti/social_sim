#!/bin/bash
#SBATCH --partition=mltheory
#SBATCH --account=mltheory
#SBATCH --nodelist=node105
#SBATCH --mem=12G
#SBATCH --cpus-per-task=4
#SBATCH --time=1-00:00:00
set -euo pipefail
REPO=/n/fs/resemble/social_sim
source "$REPO/.runtime/oat_env.sh"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60
exec "$REPO/.runtime/oat_conda/bin/python" -u "$REPO/exp3_training_transfer/polymarket/qwen3_32b_extension_20261107/recover_preparation.py"
