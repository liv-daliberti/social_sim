"""A100 launch with frozen recovery sources and job-local failure supervision."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from supervise_training import supervise


def main():
    here = Path(__file__).resolve().parent
    amendment = here / "node302_amendment_20261108.json"
    for name, digest in json.loads(amendment.read_text())["files_sha256"].items():
        if hashlib.sha256((here / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Node302 source changed: " + name)
    stage = os.environ["STAGE"]
    if stage not in ("canary", "full"):
        raise ValueError("Unexpected stage")
    out = here / "reports" / (stage + "_qwen3_32b_seed" + os.environ["SEED"] + "_j" + os.environ["SLURM_JOB_ID"])
    out.mkdir(parents=True, exist_ok=True)
    for source in [amendment, Path(__file__), here / "supervise_training.py", here / "train_node302_20261108.sbatch"]:
        shutil.copy2(source, out / source.name)
    return supervise(["bash", str(here / "train_node302_20261108.sh")], out / "train.log", out / "fatal_runtime_error.json")


if __name__ == "__main__":
    raise SystemExit(main())
