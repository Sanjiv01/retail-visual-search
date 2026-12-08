"""Fetch the prebuilt index artifacts from the Hugging Face Hub when they are not on disk.

The pipeline in scripts/ produces `artifacts/` locally. For the container build (and
for anyone who just wants to run the app) the same folder is published as a Hub
dataset: metadata, embeddings and one tarball of thumbnails.
"""
from __future__ import annotations

import tarfile

from . import config


def ensure_artifacts(log=print) -> None:
    if (config.ARTIFACTS / "metadata.parquet").exists() and (config.ARTIFACTS / "images" / "gallery").exists():
        return
    if not config.HUB_INDEX_REPO:
        raise SystemExit("artifacts/ is missing. Run the scripts/ pipeline or set RVS_HUB_REPO.")
    from huggingface_hub import snapshot_download

    log(f"downloading index artifacts from hf.co/datasets/{config.HUB_INDEX_REPO} ...")
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    snapshot_download(config.HUB_INDEX_REPO, repo_type="dataset", local_dir=config.ARTIFACTS,
                      allow_patterns=["metadata.parquet", "queries.parquet", "embeddings/*_gallery.npy", "images.tar"])
    tar_path = config.ARTIFACTS / "images.tar"
    with tarfile.open(tar_path) as tar:
        if hasattr(tarfile, "data_filter"):       # 3.12, and security backports to 3.11.4+
            tar.extractall(config.ARTIFACTS, filter="data")
        else:
            tar.extractall(config.ARTIFACTS)
    tar_path.unlink()
    log("artifacts ready")
