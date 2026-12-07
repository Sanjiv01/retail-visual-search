"""Step 6 - how do the index choices behave as the catalogue grows?

The real catalogue here is 10k products, where every index is fast. To see where
they diverge, this script inflates the real gallery embeddings to 100k and 1M
vectors: the 10k real vectors stay in place and every extra vector is a jittered
copy of a random real one (cosine 0.6-0.9 to its parent), which mimics a
catalogue crowded with look-alike variants - the hard case for product search.
Queries are the real held-out phone-photo embeddings, and the right answer is
still the real product, so "recall@10" keeps its meaning: is the true product in
the top ten, now that it has 10x or 100x more distractors around it?

For each size and index it records build time, memory, single-query latency,
that task recall@10, and the overlap with the exact top ten. The vectors are
SYNTHETIC beyond 10k; read the shape of the curves, not the absolute numbers.

Output: results/scale.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rvs import config  # noqa: E402


def inflate(base: np.ndarray, n: int, cos_range: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """Return n unit vectors: the originals, then noisy copies at a cosine drawn from cos_range."""
    d = base.shape[1]
    out = np.empty((n, d), dtype=np.float32)
    out[: len(base)] = base
    for start in range(len(base), n, 100_000):
        stop = min(n, start + 100_000)
        src = base[rng.integers(0, len(base), stop - start)]
        cos = rng.uniform(*cos_range, size=(stop - start, 1))
        sigma = np.sqrt((1 / cos**2 - 1) / d).astype(np.float32)
        chunk = src + rng.normal(0, 1, src.shape).astype(np.float32) * sigma
        out[start:stop] = chunk / np.linalg.norm(chunk, axis=1, keepdims=True)
    return out


def time_queries(index, q: np.ndarray, k: int) -> tuple[np.ndarray, float, float]:
    for i in range(20):
        index.search(q[i:i + 1], k)
    lat, ids = [], []
    for i in range(len(q)):
        t0 = time.perf_counter()
        _, row = index.search(q[i:i + 1], k)
        lat.append((time.perf_counter() - t0) * 1e3)
        ids.append(row[0])
    return np.array(ids), float(np.median(lat)), float(np.percentile(lat, 95))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="siglip")
    ap.add_argument("--sizes", nargs="+", type=int, default=[10_000, 100_000, 1_000_000])
    ap.add_argument("--n-queries", type=int, default=1500)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    k = config.TOP_K

    import pandas as pd

    base = np.load(config.emb_path(args.model, "gallery"))
    q = np.ascontiguousarray(np.load(config.emb_path(args.model, "q_phone"))[: args.n_queries])
    gt = pd.read_parquet(config.ARTIFACTS / "queries.parquet").gallery_idx.to_numpy()[: args.n_queries]
    d = base.shape[1]
    report = {"model": args.model, "dim": d, "faiss_threads": faiss.omp_get_max_threads(),
              "n_queries": len(q), "sizes": {}}

    for n in args.sizes:
        x = base if n <= len(base) else inflate(base, n, (0.6, 0.9), rng)
        n = len(x)
        row: dict = {}

        flat = faiss.IndexFlatIP(d)
        t0 = time.perf_counter(); flat.add(x); build = time.perf_counter() - t0
        exact, p50, p95 = time_queries(flat, q, k)
        def task_recall(ids):       # the real product (rows 0..10k are the real gallery) is in the top k
            return float((ids == gt[:, None]).any(1).mean())

        def overlap(ids):           # agreement with the exact top k
            return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(ids, exact)]))

        row["Flat (exact)"] = {"build_s": build, "p50_ms": p50, "p95_ms": p95, "recall@10": task_recall(exact),
                               "overlap@10": 1.0, "bytes_per_vector": d * 4}

        hnsw = faiss.IndexHNSWFlat(d, config.HNSW_M, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = config.HNSW_EF_CONSTRUCTION
        hnsw.hnsw.efSearch = config.HNSW_EF_SEARCH
        t0 = time.perf_counter(); hnsw.add(x); build = time.perf_counter() - t0
        ids, p50, p95 = time_queries(hnsw, q, k)
        row["HNSW"] = {"build_s": build, "p50_ms": p50, "p95_ms": p95, "recall@10": task_recall(ids),
                       "overlap@10": overlap(ids), "bytes_per_vector": d * 4 + config.HNSW_M * 2 * 4}
        # efSearch is the recall/latency dial: how many candidates the graph walk keeps.
        sweep = {str(config.HNSW_EF_SEARCH): {"p50_ms": p50, "recall@10": task_recall(ids), "overlap@10": overlap(ids)}}
        for ef in (128, 256, 512):
            hnsw.hnsw.efSearch = ef
            ids, p50, _ = time_queries(hnsw, q, k)
            sweep[str(ef)] = {"p50_ms": p50, "recall@10": task_recall(ids), "overlap@10": overlap(ids)}
        row["HNSW"]["ef_sweep"] = sweep
        print(f"n={n:>9,} HNSW efSearch sweep: " + "  ".join(
            f"ef={e}: {v['recall@10']:.3f} @ {v['p50_ms']:.2f}ms" for e, v in sweep.items()), flush=True)
        del hnsw

        # IVF-PQ: coarse k-means cells + 64-byte product-quantised codes (32x smaller than float32)
        nlist = int(min(4 * np.sqrt(n), n // 40))
        pq_m = 64
        ivfpq = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, nlist, pq_m, 8, faiss.METRIC_INNER_PRODUCT)
        t0 = time.perf_counter()
        ivfpq.train(x[rng.choice(n, min(n, 200_000), replace=False)])
        ivfpq.add(x)
        build = time.perf_counter() - t0
        ivfpq.nprobe = 32
        ids, p50, p95 = time_queries(ivfpq, q, k)
        row["IVF-PQ"] = {"build_s": build, "p50_ms": p50, "p95_ms": p95, "recall@10": task_recall(ids),
                         "overlap@10": overlap(ids), "bytes_per_vector": pq_m + 8, "nlist": nlist, "nprobe": 32}
        del ivfpq, flat

        for name, r in row.items():
            r["memory_mb"] = r["bytes_per_vector"] * n / 1e6
            print(f"n={n:>9,} {name:<13} build={r['build_s']:7.1f}s p50={r['p50_ms']:8.3f}ms "
                  f"recall@10={r['recall@10']:.3f} overlap@10={r['overlap@10']:.3f} mem={r['memory_mb']:8.0f}MB", flush=True)
        report["sizes"][str(n)] = row
        del x

    config.RESULTS.mkdir(exist_ok=True)
    (config.RESULTS / "scale.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
