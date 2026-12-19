#!/bin/bash
#SBATCH --partition=mltheory
#SBATCH --account=mltheory
#SBATCH --nodelist=node302
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:8
#SBATCH --mem=440G
#SBATCH --time=1-00:00:00
set -euo pipefail
exec /n/fs/resemble/social_sim/.runtime/oat_conda/bin/python /n/fs/resemble/social_sim/exp3_training_transfer/polymarket/qwen25_72b_matched50_20261110/supervise_ray_owner.py
