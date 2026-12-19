#!/bin/bash
#SBATCH --partition=mltheory
#SBATCH --account=mltheory
#SBATCH --nodelist=node302
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=220G
#SBATCH --time=1-00:00:00
set -euo pipefail
exec /n/fs/resemble/social_sim/.runtime/oat_conda/bin/python /n/fs/resemble/social_sim/exp3_training_transfer/polymarket/qwen3_14b_matched50_seeds5_20261111/supervise_ray_owner.py
