"""Stop this training allocation on a fatal Ray/Gloo error; never stop other jobs."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

FATAL = ("Failed to connect to GCS within 60 seconds", "Timed out waiting 3600000ms for recv operation")


def supervise(command, log, failure, poll=15):
    process = subprocess.Popen(command, start_new_session=True)
    offset = 0
    tail = ""
    while True:
        code = process.poll()
        if code is not None:
            return code if code >= 0 else 128 - code
        if log.exists():
            with log.open(errors="replace") as stream:
                stream.seek(offset)
                chunk = stream.read()
                offset = stream.tell()
            combined = tail + chunk
            match = next((message for message in FATAL if message in combined), None)
            tail = combined[-512:]
            if match:
                failure.write_text(json.dumps({"status": "fatal_runtime_error", "error": match,
                    "job_id": os.environ.get("SLURM_JOB_ID"), "time_unix": time.time()}, indent=2))
                print("Fatal training error; stopping this job: " + match, flush=True)
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                # Descendants may outlive the launcher. This is our newly created group.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return 70
        time.sleep(poll)


def main():
    import hashlib
    import shutil
    here = Path(__file__).resolve().parent
    amendment = here / "runtime_recovery_amendment_20261108.json"
    for name, digest in json.loads(amendment.read_text())["files_sha256"].items():
        if hashlib.sha256((here / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Recovery source changed: " + name)
    out = here / "reports" / ("full_qwen3_32b_seed" + os.environ["SEED"] + "_j" + os.environ["SLURM_JOB_ID"])
    out.mkdir(parents=True, exist_ok=True)
    for source in [amendment, Path(__file__), here / "train_a6000_supervised.sbatch"]:
        shutil.copy2(source, out / source.name)
    return supervise(["bash", str(here / "train_a6000_normalized.sbatch")],
        out / "train.log", out / "fatal_runtime_error.json")


if __name__ == "__main__":
    raise SystemExit(main())
