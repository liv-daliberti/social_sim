#!/bin/bash
#SBATCH --partition=mltheory
#SBATCH --account=mltheory
#SBATCH --nodelist=node302
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
set -euo pipefail
REPO=/n/fs/resemble/social_sim
source "$REPO/.runtime/oat_env.sh"
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
: "${MODEL_KEY:?}"
"$REPO/.runtime/oat_conda/bin/python" "$REPO/exp3_training_transfer/polymarket/reproduction_20261106/evaluate.py" --model-key "$MODEL_KEY"
