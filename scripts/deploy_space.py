"""Assemble and push the Hugging Face Space (Docker SDK: app + Postgres/pgvector in one container).

Usage: python scripts/deploy_space.py [--repo user/retail-visual-search] [--stage-only]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["app.py", "start.sh", "Dockerfile", "requirements.txt", "rvs", "examples", "results/metrics.json",
           "docs/img/recall_light.png", "docs/img/robustness_light.png"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="sanjivsridhar01/retail-visual-search")
    ap.add_argument("--stage-only", action="store_true", help="assemble build/space and stop (for a local docker build)")
    args = ap.parse_args()

    stage = ROOT / "build" / "space"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    for rel in INCLUDE:
        src, dst = ROOT / rel, stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)
    shutil.copy2(ROOT / "deploy" / "SPACE_README.md", stage / "README.md")
    (stage / "start.sh").write_bytes((stage / "start.sh").read_bytes().replace(b"\r\n", b"\n"))

    if args.stage_only:
        print(f"staged {stage}")
        return
    api = HfApi()
    api.create_repo(args.repo, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(repo_id=args.repo, repo_type="space", folder_path=str(stage), delete_patterns=["*"],
                      commit_message="Deploy app")
    print(f"deployed https://huggingface.co/spaces/{args.repo}")


if __name__ == "__main__":
    main()
