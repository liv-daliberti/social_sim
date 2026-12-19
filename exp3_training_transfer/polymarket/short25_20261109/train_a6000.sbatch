#!/bin/bash
#SBATCH --partition=cs
#SBATCH --account=allcs
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -euo pipefail
bash /n/fs/resemble/social_sim/exp3_training_transfer/polymarket/short25_20261109/train.sbatch
