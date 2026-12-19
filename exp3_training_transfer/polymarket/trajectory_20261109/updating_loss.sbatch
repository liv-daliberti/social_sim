#!/bin/bash
#SBATCH --account=mltheory
#SBATCH --partition=mltheory
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
P=/n/fs/resemble/social_sim/exp3_training_transfer/polymarket/trajectory_20261109
PY=/usr/local/anaconda3/2024.02/bin/python
if [ ! -x "$PY" ]; then PY=/n/fs/resemble/social_sim/.runtime/oat_conda/bin/python; fi
"$PY" - "$P" <<'CHECK'
from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1]);m=json.loads((p/'updating_loss_amendment.json').read_text())
for name,digest in m['source_hashes'].items():
 assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,name
CHECK
exec "$PY" "$P/updating_loss.py" --tag "$TAG"
