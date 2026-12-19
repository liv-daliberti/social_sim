#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
set -euo pipefail
/n/fs/resemble/social_sim/.runtime/oat_conda/bin/python /n/fs/resemble/social_sim/exp3_training_transfer/polymarket/trajectory_20261109/summarize.py
