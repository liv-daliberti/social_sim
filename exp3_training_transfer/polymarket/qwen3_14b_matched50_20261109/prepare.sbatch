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
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
"$REPO/.runtime/oat_conda/bin/python" -u "$REPO/exp3_training_transfer/polymarket/qwen3_14b_matched50_20261109/prepare.py"
"$REPO/.runtime/oat_conda/bin/python" -u "/n/fs/resemble/social_sim/exp3_training_transfer/polymarket/qwen3_14b_matched50_20261109/verify_inputs.py" --model-key qwen3_14b --out "/n/fs/resemble/social_sim/exp3_training_transfer/polymarket/qwen3_14b_matched50_20261109/preparation_preflight.json"
