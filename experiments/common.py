"""Shared command-line interface for the paper's four offline result summaries."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "release"))
from manage import verify_component
from prepare_results import write_results


def run(experiment: int):
    parser = argparse.ArgumentParser(
        description=f"Export saved results for paper Experiment {experiment}; no model calls."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Directory downloaded from the Hugging Face dataset",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory for CSV, JSONL, Markdown and provenance",
    )
    parser.add_argument(
        "--verify-data",
        action="store_true",
        help="Verify every downloaded data file before summarizing",
    )
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.data_root.resolve()):
        raise ValueError("Save outputs outside the downloaded data directory")
    if args.verify_data:
        verify_component(args.data_root)
    write_results(args.out, args.data_root, [experiment])
