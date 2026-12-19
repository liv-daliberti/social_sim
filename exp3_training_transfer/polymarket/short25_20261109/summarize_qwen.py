"""Apply the recorded Qwen-only scope to the frozen validated summarizer."""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

def main():
    subprocess.run([sys.executable, str(HERE / "summarize.py")], check=True)
    job = os.environ.get("SLURM_JOB_ID", "local")
    source = HERE / "summaries" / f"summary_all_{job}.json"
    report = json.loads(source.read_text())
    models = {"qwen3_4b", "qwen3_8b"}
    report["points"] = [r for r in report["points"] if r["model_key"] in models]
    short = [r for r in report["points"] if r["lineage"] == "short25"]
    expected = {(m, s) for m in models for s in (42, 43, 44)}
    if len(short) != 6 or {(r["model_key"], r["seed"]) for r in short} != expected:
        raise ValueError("Missing or duplicate Qwen short-run results")
    if any(r["news_status"] != "complete" or r["historical_status"] != "complete" for r in short):
        raise ValueError("Qwen evaluations are incomplete")
    report["scope_amendment"] = json.loads((HERE / "qwen_only_amendment.json").read_text())
    report["source_summary"] = str(source)
    report["note"] += " Qwen-only scope requested after early results; Llama retained in original records. 32B is a separate paused campaign."
    target = HERE / "summaries" / f"summary_qwen_{job}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(target)
    print(json.dumps({"summary": str(target), "completed_short_runs": len(short)}))

if __name__ == "__main__":
    main()
