"""Download the public data release, preserving the repository-relative layout."""

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument(
        "--revision",
        default="main",
        help="Use a dataset commit SHA for a pinned download",
    )
    args = parser.parse_args()
    snapshot_download(
        repo_id="od2961/inductive-forecasting-data",
        repo_type="dataset",
        revision=args.revision,
        local_dir=args.out,
    )
    print(args.out.resolve())
