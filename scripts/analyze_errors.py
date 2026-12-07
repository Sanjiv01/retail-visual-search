"""Error analysis for one model on the phone-photo queries.

Prints where the true match lands, how often a miss is at least the right brand,
how the models overlap, and writes contact sheets of hits and misses to build/
so examples for the README can be picked by eye (results/example_picks.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rvs import config  # noqa: E402


def norm_brand(b: str) -> str:
    return "".join(ch for ch in (b or "").lower() if ch.isalnum())


def sheet(rows, gal, G, Q, path: Path, S: int = 150) -> None:
    root = config.ARTIFACTS / "images"
    img = Image.new("RGB", (5 * S + 60, len(rows) * (S + 22)), "white")
    d = ImageDraw.Draw(img)
    for r, q in enumerate(rows):
        sims = Q[q.qid] @ G.T
        top = np.argsort(-sims)[:3]
        cells = [root / q.phone_image] + [root / gal.image[int(i)] for i in top] + [root / gal.image[int(q.gallery_idx)]]
        for c, p in enumerate(cells):
            im = ImageOps.contain(Image.open(p).convert("RGB"), (S - 4, S - 4))
            img.paste(im, (c * S + (40 if c == 4 else 0) + (10 if c else 0), r * (S + 22)))
        rank = int((sims > sims[q.gallery_idx]).sum()) + 1
        d.text((0, r * (S + 22) + S), f"qid {q.qid} rank {rank} | {q['name'][:40]} | top1: {gal['name'][int(top[0])][:40]}", fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=85)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dinov2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gal = pd.read_parquet(config.ARTIFACTS / "metadata.parquet")
    qs = pd.read_parquet(config.ARTIFACTS / "queries.parquet")
    pq = pd.read_parquet(config.RESULTS / "per_query.parquet")
    me = pq[(pq.model == args.model) & (pq.query_set == "phone")].set_index("qid")
    n = len(me)
    miss = me[me["rank"] > 1]
    gt_brand = qs.set_index("qid").brand.map(norm_brand)
    top_brand = gal.brand.map(norm_brand).to_numpy()[miss.top1_idx.to_numpy()]
    same_brand = (gt_brand.loc[miss.index].to_numpy() == top_brand) & (top_brand != "")
    out = {
        "model": args.model, "n_queries": n,
        "rank_1": float((me["rank"] == 1).mean()), "rank_2_10": float(me["rank"].between(2, 10).mean()),
        "rank_11_100": float(me["rank"].between(11, 100).mean()), "rank_over_100": float((me["rank"] > 100).mean()),
        "misses": int(len(miss)), "misses_same_brand_top1": float(same_brand.mean()),
        "median_score_hit": float(me[me["rank"] == 1].top1_score.median()),
        "median_score_miss_top1": float(miss.top1_score.median()),
        "median_gt_score_miss": float(miss.gt_score.median()),
    }
    # agreement between models
    wide = pq[pq.query_set == "phone"].pivot(index="qid", columns="model", values="rank")
    out["all_models_hit@1"] = float((wide == 1).all(axis=1).mean())
    out["any_model_hit@1"] = float((wide == 1).any(axis=1).mean())
    out["no_model_hit@10"] = float((wide > 10).all(axis=1).mean())
    # by aisle
    by = me.join(qs.set_index("qid").aisle).groupby("aisle")["rank"].agg(n="size", r1=lambda r: (r == 1).mean(),
                                                                          r10=lambda r: (r <= 10).mean())
    out["by_aisle"] = {k: {"n": int(v.n), "recall@1": float(v.r1), "recall@10": float(v.r10)} for k, v in by.iterrows()}
    print(json.dumps(out, indent=2))
    (config.RESULTS / "error_analysis.json").write_text(json.dumps(out, indent=2))

    G, Q = np.load(config.emb_path(args.model, "gallery")), np.load(config.emb_path(args.model, "q_phone"))
    qsi = qs.set_index("qid", drop=False)
    rng = np.random.default_rng(args.seed)
    hard = miss[miss["rank"] > 10].index.to_numpy()
    near = miss[miss["rank"] <= 10].index.to_numpy()
    hits = me[me["rank"] == 1].index.to_numpy()
    for name, ids in (("misses_hard", hard), ("misses_near", near), ("hits", hits)):
        pick = rng.choice(ids, size=min(14, len(ids)), replace=False)
        sheet([qsi.loc[i] for i in pick], gal, G, Q, config.ROOT / "build" / f"{name}.jpg")
    print("contact sheets in build/")


if __name__ == "__main__":
    main()
