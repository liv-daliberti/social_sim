#!/bin/bash
#SBATCH --partition=cs,all
#SBATCH --account=allcs
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:a6000:4
#SBATCH --mem=220G
#SBATCH --time=2-00:00:00
set -euo pipefail
exec /n/fs/resemble/social_sim/.runtime/oat_conda/bin/python /n/fs/resemble/social_sim/exp3_training_transfer/polymarket/qwen3_32b_a6000_matched50_20261111/supervise_ray_owner.py
