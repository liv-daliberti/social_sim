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
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
STUDY="$REPO/exp3_training_transfer/polymarket/fixed_history"
exec "$REPO/.runtime/oat_conda/bin/python" -u "$STUDY/incremental.py" analyze \
 --plan "$STUDY/artifacts/frozen_incremental_20261106" \
 --results "$STUDY/artifacts/incremental_results_20261106" \
 --out "$STUDY/artifacts/incremental_results_20261106/analysis.json"
