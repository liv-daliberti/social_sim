#!/bin/bash
#SBATCH --partition=mltheory
#SBATCH --account=mltheory
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
set -euo pipefail
exec python /n/fs/resemble/social_sim/exp3_training_transfer/polymarket/factual_news_pilot_14b_20261110/pilot.py analyze
