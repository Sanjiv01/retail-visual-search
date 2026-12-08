"""Publish artifacts/ (metadata, embeddings, thumbnails) as a Hugging Face dataset.

The container build and `rvs.bootstrap.ensure_artifacts()` download from here, so the
demo can be run without re-crawling images or owning a GPU.

Usage: python scripts/publish_index.py [--repo user/name]
"""
from __future__ import annotations

import argparse
import sys
import tarfile
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rvs import config  # noqa: E402

CARD = """---
license: cc-by-sa-3.0
pretty_name: Retail Visual Search index
tags: [image-retrieval, embeddings, faiss, pgvector, open-food-facts]
---
# Retail Visual Search - prebuilt index

Artifacts for the [Retail Visual Search]({github}) demo.

| File | What |
|---|---|
| `metadata.parquet` | {n_gallery:,} gallery products: barcode, name, brand, aisle, image path, source URL |
| `queries.parquet` | {n_queries:,} held-out query photos and the gallery row each should retrieve |
| `embeddings/{{clip,siglip,dinov2}}_gallery.npy` | L2-normalised float32 gallery embeddings |
| `embeddings/*_q_*.npy` | query embeddings (clean, phone, and phone + each corruption) |
| `images.tar` | 400px gallery and query images |

## Source and licence
Images and product data come from [Open Food Facts](https://world.openfoodfacts.org) and
[Open Beauty Facts](https://world.openbeautyfacts.org), contributed by their communities.
The database is under the Open Database License (ODbL); product images are under
Creative Commons Attribution-ShareAlike (CC BY-SA 3.0). Brand names and packaging are
trademarks of their owners and appear here only as retrieval test data.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=config.HUB_INDEX_REPO)
    ap.add_argument("--github", default="https://github.com/Sanjiv01/retail-visual-search")
    args = ap.parse_args()

    import pandas as pd

    art = config.ARTIFACTS
    tar_path = art / "images.tar"
    with tarfile.open(tar_path, "w") as tar:           # JPEGs are already compressed
        tar.add(art / "images", arcname="images")
    card = CARD.format(github=args.github, n_gallery=len(pd.read_parquet(art / "metadata.parquet")),
                       n_queries=len(pd.read_parquet(art / "queries.parquet")))
    (art / "README.md").write_text(card, encoding="utf-8")

    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", exist_ok=True)
    api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=str(art),
                      allow_patterns=["README.md", "metadata.parquet", "queries.parquet", "embeddings/*.npy", "images.tar"],
                      commit_message="Publish index artifacts")
    tar_path.unlink()
    print(f"published https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
