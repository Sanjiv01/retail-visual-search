"""Step 4 - measure retrieval quality and latency.

Protocol
--------
* Gallery: one front-of-pack image per product.
* Queries: a *different photograph* of a gallery product (held out, never indexed).
  Each query has exactly one correct answer, so recall@k == hit-rate@k.
    - clean : the editor-cropped version of the held-out photo
    - phone : the raw, uncropped contributor phone photo
* Every (model x index) pair is run one query at a time, the way the app serves
  them, after a warm-up. Latency is index search only; embedding latency is
  measured separately (single image, CPU and GPU) and added for the end-to-end figure.
* Robustness: the phone queries are re-run under each synthetic corruption
  (exact index, so the numbers isolate the embedding model).

Outputs: results/metrics.json, results/benchmark.csv, results/robustness.csv,
results/per_query.parquet
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rvs import augment, config  # noqa: E402
from rvs.indexes import FaissFlatIndex, FaissHNSWIndex, PgVectorIndex, pg_table  # noqa: E402
from rvs.models import Embedder  # noqa: E402

KS = (1, 5, 10)


def wilson_halfwidth(p: float, n: int, z: float = 1.96) -> float:
    """Half-width of the 95% Wilson score interval for a proportion."""
    denom = 1 + z * z / n
    return z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom


def run_backend(index, q: np.ndarray, gt: np.ndarray, exact_ids: np.ndarray | None, warmup: int = 25):
    """Query one at a time. Returns metrics dict + the (n, 10) id matrix."""
    for i in range(min(warmup, len(q))):
        index.search(q[i:i + 1], config.TOP_K)
    lat = np.empty(len(q))
    ids = np.empty((len(q), config.TOP_K), dtype=np.int64)
    for i in range(len(q)):
        t0 = time.perf_counter()
        _, row = index.search(q[i:i + 1], config.TOP_K)
        lat[i] = (time.perf_counter() - t0) * 1e3
        ids[i] = row[0]
    hit = ids == gt[:, None]
    m = {f"recall@{k}": float(hit[:, :k].any(1).mean()) for k in KS}
    m["recall@1_ci"] = float(wilson_halfwidth(m["recall@1"], len(q)))
    m["recall@10_ci"] = float(wilson_halfwidth(m["recall@10"], len(q)))
    rr = np.where(hit.any(1), 1.0 / (hit.argmax(1) + 1), 0.0)
    m["mrr@10"] = float(rr.mean())
    m["latency_ms_p50"] = float(np.median(lat))
    m["latency_ms_p95"] = float(np.percentile(lat, 95))
    m["latency_ms_mean"] = float(lat.mean())
    if exact_ids is not None:  # how much of the exact top-10 the ANN index returns
        overlap = [len(set(a) & set(b)) / config.TOP_K for a, b in zip(ids, exact_ids)]
        m["ann_recall@10_vs_exact"] = float(np.mean(overlap))
    return m, ids


def embed_latency(key: str, paths: list[Path], device: str, n: int = 40) -> dict:
    """Median single-image embedding latency (preprocess + forward), ms."""
    emb = Embedder(key, device=device)
    imgs = [Image.open(p).convert("RGB") for p in paths[:n + 5]]
    for im in imgs[:5]:
        emb.embed([im])
    lat = []
    for im in imgs[5:]:
        t0 = time.perf_counter()
        emb.embed([im])
        if device == "cuda":
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) * 1e3)
    del emb
    return {"p50": float(np.median(lat)), "p95": float(np.percentile(lat, 95))}


def pg_server_stats(dsn: str, table: str, q: np.ndarray) -> dict:
    """Where pgvector's time goes: wire round trip, server-side execution, and how the vectors are stored."""
    import psycopg
    from pgvector.psycopg import register_vector

    out: dict = {}
    for mode in ("hnsw", "exact"):
        conn = psycopg.connect(dsn, autocommit=True)
        register_vector(conn)
        if mode == "hnsw":
            conn.execute(f"SET hnsw.ef_search = {int(config.PG_HNSW_EF_SEARCH)}")
        else:
            conn.execute("SET enable_indexscan = off")
            conn.execute("SET enable_bitmapscan = off")
        times = [conn.execute(f"EXPLAIN (ANALYZE, FORMAT JSON) SELECT id FROM {table} ORDER BY embedding <=> %s LIMIT 10",
                              (v,)).fetchone()[0][0]["Execution Time"] for v in q]
        out[mode] = round(float(np.median(times[20:])), 3)        # includes EXPLAIN's instrumentation overhead
        if mode == "hnsw":
            rt = []
            for _ in range(200):
                t0 = time.perf_counter()
                conn.execute("SELECT 1").fetchone()
                rt.append((time.perf_counter() - t0) * 1e3)
            out["roundtrip_select1"] = round(float(np.median(rt)), 3)
            out["heap_mb"] = round(float(conn.execute(f"SELECT pg_relation_size('{table}') / 1e6").fetchone()[0]), 1)
            out["toast_mb"] = round(float(conn.execute(
                "SELECT pg_total_relation_size(reltoastrelid) / 1e6 FROM pg_class WHERE relname = %s", (table,)).fetchone()[0]), 1)
        conn.close()
    return out


def robustness_only() -> None:
    """Refresh results/robustness.csv and the robustness block of metrics.json from saved embeddings."""
    metrics = json.loads((config.RESULTS / "metrics.json").read_text())
    gt = pd.read_parquet(config.ARTIFACTS / "queries.parquet").gallery_idx.to_numpy()
    rows = []
    for key, mm in metrics["models"].items():
        flat = FaissFlatIndex.load(config.ARTIFACTS / "indexes" / f"{key}_flat.faiss")
        base = mm["sets"]["phone"]["faiss-flat"]
        rows.append({"model": key, "model_label": mm["label"], "corruption": "none",
                     "corruption_label": "Phone photo (as shot)",
                     "recall@1": base["recall@1"], "recall@10": base["recall@10"]})
        for name, (label, _) in augment.CORRUPTIONS.items():
            _, ids = flat.search(np.load(config.emb_path(key, f"q_phone__{name}")), config.TOP_K)
            hit = ids == gt[:, None]
            r1, r10 = float(hit[:, :1].any(1).mean()), float(hit.any(1).mean())
            mm["robustness"][name] = {"label": label, "recall@1": r1, "recall@10": r10}
            rows.append({"model": key, "model_label": mm["label"], "corruption": name,
                         "corruption_label": label, "recall@1": r1, "recall@10": r10})
            print(f"[{key}] robust {name:<12} R@1={r1:.3f} R@10={r10:.3f}")
    (config.RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(rows).to_csv(config.RESULTS / "robustness.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(config.MODELS))
    ap.add_argument("--dsn", default=config.PGVECTOR_DSN)
    ap.add_argument("--skip-embed-latency", action="store_true")
    ap.add_argument("--robustness-only", action="store_true",
                    help="recompute only the corruption table (keeps existing recall/latency numbers)")
    args = ap.parse_args()
    if args.robustness_only:
        return robustness_only()

    gallery = pd.read_parquet(config.ARTIFACTS / "metadata.parquet")
    queries = pd.read_parquet(config.ARTIFACTS / "queries.parquet")
    gt = queries.gallery_idx.to_numpy()
    idx_dir = config.ARTIFACTS / "indexes"
    phone_paths = [config.ARTIFACTS / "images" / p for p in queries.phone_image]

    try:
        import cpuinfo  # optional
        cpu = cpuinfo.get_cpu_info()["brand_raw"]
    except Exception:
        cpu = platform.processor()
    metrics: dict = {
        "n_gallery": int(len(gallery)), "n_queries": int(len(queries)),
        "hardware": {"cpu": cpu, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                     "torch_threads": torch.get_num_threads()},
        "params": {"faiss_hnsw": {"M": config.HNSW_M, "efConstruction": config.HNSW_EF_CONSTRUCTION,
                                  "efSearch": config.HNSW_EF_SEARCH},
                   "pgvector_hnsw": {"m": config.PG_HNSW_M, "ef_construction": config.PG_HNSW_EF_CONSTRUCTION,
                                     "ef_search": config.PG_HNSW_EF_SEARCH}},
        "models": {},
    }
    bench_rows, robust_rows, per_query = [], [], []

    for key in args.models:
        spec = config.MODELS[key]
        G = np.load(config.emb_path(key, "gallery"))
        backends = [FaissFlatIndex.load(idx_dir / f"{key}_flat.faiss"),
                    FaissHNSWIndex.load(idx_dir / f"{key}_hnsw.faiss")]
        if args.dsn:
            backends += [PgVectorIndex(args.dsn, pg_table(key), spec.dim, "exact"),
                         PgVectorIndex(args.dsn, pg_table(key), spec.dim, "hnsw")]
        mm: dict = {"label": spec.label, "hf_id": spec.hf_id, "dim": spec.dim, "sets": {}, "robustness": {}}

        for qset in ("clean", "phone"):
            Q = np.load(config.emb_path(key, f"q_{qset}"))
            mm["sets"][qset] = {}
            exact_ids = None
            for b in backends:
                m, ids = run_backend(b, Q, gt, exact_ids)
                if b.name == "faiss-flat":
                    exact_ids = ids
                mm["sets"][qset][b.name] = m
                bench_rows.append({"model": key, "model_label": spec.label, "query_set": qset,
                                   "index": b.name, "index_label": b.label, **m})
                print(f"[{key}] {qset:<5} {b.name:<14} R@1={m['recall@1']:.3f} R@10={m['recall@10']:.3f} "
                      f"p50={m['latency_ms_p50']:.2f}ms p95={m['latency_ms_p95']:.2f}ms")

            # exact full ranking for error analysis
            sims = Q @ G.T
            gt_score = sims[np.arange(len(Q)), gt]
            rank = (sims > gt_score[:, None]).sum(1) + 1
            top = sims.argmax(1)
            per_query.append(pd.DataFrame({
                "model": key, "query_set": qset, "qid": queries.qid.to_numpy(), "rank": rank,
                "gt_score": gt_score, "top1_idx": top, "top1_score": sims[np.arange(len(Q)), top],
            }))

        # robustness: exact search over corrupted phone queries
        flat = backends[0]
        base = mm["sets"]["phone"]["faiss-flat"]
        robust_rows.append({"model": key, "model_label": spec.label, "corruption": "none",
                            "corruption_label": "Phone photo (as shot)",
                            "recall@1": base["recall@1"], "recall@10": base["recall@10"]})
        for name, (label, _) in augment.CORRUPTIONS.items():
            Qc = np.load(config.emb_path(key, f"q_phone__{name}"))
            _, ids = flat.search(Qc, config.TOP_K)
            hit = ids == gt[:, None]
            r1, r10 = float(hit[:, :1].any(1).mean()), float(hit.any(1).mean())
            mm["robustness"][name] = {"label": label, "recall@1": r1, "recall@10": r10}
            robust_rows.append({"model": key, "model_label": spec.label, "corruption": name,
                                "corruption_label": label, "recall@1": r1, "recall@10": r10})
            print(f"[{key}] robust {name:<12} R@1={r1:.3f} R@10={r10:.3f}")

        if args.dsn:
            mm["pg_server_ms"] = pg_server_stats(args.dsn, pg_table(key), np.load(config.emb_path(key, "q_phone"))[:200])
        if not args.skip_embed_latency:
            mm["embed_latency_ms"] = {"cpu": embed_latency(key, phone_paths, "cpu")}
            if torch.cuda.is_available():
                mm["embed_latency_ms"]["gpu"] = embed_latency(key, phone_paths, "cuda")
            print(f"[{key}] embed latency {mm['embed_latency_ms']}")

        for b in backends:
            if hasattr(b, "close"):
                b.close()
        metrics["models"][key] = mm

    config.RESULTS.mkdir(exist_ok=True)
    (config.RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(bench_rows).to_csv(config.RESULTS / "benchmark.csv", index=False)
    pd.DataFrame(robust_rows).to_csv(config.RESULTS / "robustness.csv", index=False)
    pd.concat(per_query).to_parquet(config.RESULTS / "per_query.parquet", index=False)
    print("wrote results/")


if __name__ == "__main__":
    main()
