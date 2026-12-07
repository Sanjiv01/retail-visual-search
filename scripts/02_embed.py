"""Step 2 - embed gallery, query and corrupted-query images with every model.

Outputs L2-normalised float32 matrices under artifacts/embeddings/:
    {model}_gallery.npy                 one row per gallery product
    {model}_q_clean.npy                 held-out queries, editor-cropped
    {model}_q_phone.npy                 held-out queries, raw uncropped phone photo
    {model}_q_phone__{corruption}.npy   phone queries + synthetic corruption
and results/embed_throughput.json (images/second per model on this machine).

Usage: python scripts/02_embed.py [--models clip siglip dinov2] [--batch-size 64]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rvs import augment, config  # noqa: E402
from rvs.models import Embedder  # noqa: E402


def load(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def embed_paths(embedder: Embedder, paths: list[Path], batch_size: int, desc: str,
                transform=None) -> tuple[np.ndarray, float]:
    """Decode on a thread pool, embed in GPU batches. Returns (matrix, images/sec)."""
    out = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        for start in tqdm(range(0, len(paths), batch_size), desc=desc, leave=False):
            imgs = list(pool.map(load, paths[start:start + batch_size]))
            if transform is not None:
                imgs = [transform(im, start + j) for j, im in enumerate(imgs)]
            out.append(embedder.embed(imgs))
    mat = np.concatenate(out)
    return mat, len(paths) / (time.perf_counter() - t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(config.MODELS))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--only-corruptions", nargs="+", default=None,
                    help="re-embed just these corruptions (skips gallery and base queries)")
    args = ap.parse_args()

    gallery = pd.read_parquet(config.ARTIFACTS / "metadata.parquet")
    queries = pd.read_parquet(config.ARTIFACTS / "queries.parquet")
    img_root = config.ARTIFACTS / "images"
    g_paths = [img_root / p for p in gallery.image]
    qc_paths = [img_root / p for p in queries.clean_image]
    qp_paths = [img_root / p for p in queries.phone_image]

    (config.ARTIFACTS / "embeddings").mkdir(parents=True, exist_ok=True)
    config.RESULTS.mkdir(exist_ok=True)
    throughput = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                  "batch_size": args.batch_size, "models": {}}

    for key in args.models:
        emb = Embedder(key)
        print(f"[{key}] {emb.spec.hf_id} on {emb.device}")
        if not args.only_corruptions:
            mat, ips = embed_paths(emb, g_paths, args.batch_size, f"{key} gallery")
            assert mat.shape == (len(gallery), emb.spec.dim), mat.shape
            assert np.allclose(np.linalg.norm(mat, axis=1), 1.0, atol=1e-4)
            np.save(config.emb_path(key, "gallery"), mat)
            throughput["models"][key] = {"gallery_images_per_sec": round(ips, 1), "n_gallery": len(gallery)}
            print(f"  gallery {mat.shape}  {ips:.0f} img/s (decode + preprocess + forward)")
            np.save(config.emb_path(key, "q_clean"), embed_paths(emb, qc_paths, args.batch_size, f"{key} q_clean")[0])
            np.save(config.emb_path(key, "q_phone"), embed_paths(emb, qp_paths, args.batch_size, f"{key} q_phone")[0])
        for name in (args.only_corruptions or augment.CORRUPTIONS):
            mat, _ = embed_paths(
                emb, qp_paths, args.batch_size, f"{key} {name}",
                transform=lambda im, seed, name=name: augment.apply(name, im, seed=seed),
            )
            np.save(config.emb_path(key, f"q_phone__{name}"), mat)
        del emb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not args.only_corruptions:
        (config.RESULTS / "embed_throughput.json").write_text(json.dumps(throughput, indent=2))
    print("done")


if __name__ == "__main__":
    main()
