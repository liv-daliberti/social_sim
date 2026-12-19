#!/bin/bash
#SBATCH --partition=cs
#SBATCH --account=allcs
#SBATCH --gres=gpu:a5000:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
set -euo pipefail
REPO=/n/fs/resemble/social_sim
CAMPAIGN="$REPO/exp3_training_transfer/polymarket/trajectory_20261109"
source "$REPO/.runtime/oat_env.sh"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$(mktemp -d /tmp/exp4eval.${SLURM_JOB_ID}.XXXXXX)"
export RAY_TMPDIR="$TMPDIR"
PY="$REPO/.runtime/oat_conda/bin/python"
exec "$PY" -u "$CAMPAIGN/replay_eval.py" --model-key "$MODEL_KEY" --seed "$SEED"
