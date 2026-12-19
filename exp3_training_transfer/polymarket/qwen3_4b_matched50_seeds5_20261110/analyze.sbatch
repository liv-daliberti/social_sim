#!/bin/bash
#SBATCH --partition=mltheory
#SBATCH --account=mltheory
#SBATCH --nodelist=node105
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
set -euo pipefail
REPO=/n/fs/resemble/social_sim
source "$REPO/.runtime/oat_env.sh"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
exec "$REPO/.runtime/oat_conda/bin/python" -u "$REPO/exp3_training_transfer/polymarket/qwen3_4b_matched50_seeds5_20261110/analyze_matched.py"
