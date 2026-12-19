"""A100 launch with frozen recovery sources and job-local failure supervision."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from supervise_training import supervise


def main():
    here = Path(__file__).resolve().parent
    amendment = here / "ray_owner_amendment_20261108.json"
    for name, digest in json.loads(amendment.read_text())["files_sha256"].items():
        if hashlib.sha256((here / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Node302 source changed: " + name)
    stage = os.environ["STAGE"]
    if stage not in ("canary", "full"):
        raise ValueError("Unexpected stage")
    out = here / "reports" / (stage + "_qwen3_32b_seed" + os.environ["SEED"] + "_j" + os.environ["SLURM_JOB_ID"])
    out.mkdir(parents=True, exist_ok=True)
    for source in [amendment, Path(__file__), here / "supervise_training.py", here / "train_node302_ray_owner.sbatch"]:
        shutil.copy2(source, out / source.name)
    try:
        return supervise(["bash", str(here / "train_node302_ray_owner.sh")], out / "train.log", out / "fatal_runtime_error.json")
    finally:
        marker = out / "runtime_tmp_path.txt"
        if marker.exists():
            temporary = Path(marker.read_text().strip())
            for session in (temporary / "ray").glob("session_*"):
                if session.is_symlink():
                    continue
                target = out / "ray_diagnostics" / session.name
                target.mkdir(parents=True, exist_ok=True)
                for name in ("gcs_server.out", "gcs_server.err", "raylet.out", "raylet.err", "dashboard_agent.log", "monitor.log"):
                    source = session / "logs" / name
                    if source.exists():
                        shutil.copy2(source, target / name)
        cgroup = Path("/sys/fs/cgroup/system.slice/slurmstepd.scope") / ("job_" + os.environ["SLURM_JOB_ID"])
        for name in ("memory.events", "memory.peak"):
            source = cgroup / name
            if source.exists():
                (out / name).write_text(source.read_text())


if __name__ == "__main__":
    raise SystemExit(main())
