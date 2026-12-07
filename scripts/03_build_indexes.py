"""Step 3 - build every index for every model.

FAISS indexes are written to artifacts/indexes/. pgvector tables are (re)built
when PGVECTOR_DSN is set (`docker compose up -d` gives you one on :5433).
Build time and on-disk size are logged to results/index_build.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rvs import config  # noqa: E402
from rvs.indexes import FaissFlatIndex, FaissHNSWIndex, PgVectorIndex, pg_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(config.MODELS))
    ap.add_argument("--dsn", default=config.PGVECTOR_DSN)
    args = ap.parse_args()

    out_dir = config.ARTIFACTS / "indexes"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    for key in args.models:
        vecs = np.load(config.emb_path(key, "gallery"))
        n, d = vecs.shape
        report[key] = {"n": n, "dim": d, "raw_float32_mb": round(vecs.nbytes / 1e6, 1)}

        for cls, fname in ((FaissFlatIndex, f"{key}_flat.faiss"), (FaissHNSWIndex, f"{key}_hnsw.faiss")):
            idx = cls(d).build(vecs)
            idx.save(out_dir / fname)
            report[key][idx.name] = {
                "build_seconds": round(idx.build_seconds, 3),
                "size_mb": round((out_dir / fname).stat().st_size / 1e6, 1),
            }
            print(f"[{key}] {idx.name:<11} n={idx.size:,} build={idx.build_seconds:.2f}s")

        if args.dsn:
            pg = PgVectorIndex(args.dsn, pg_table(key), d, mode="hnsw").build(vecs)
            table_mb, index_mb = pg.conn.execute(
                "SELECT pg_table_size(%s::regclass) / 1e6, pg_relation_size(%s::regclass) / 1e6",
                (pg.table, f"{pg.table}_hnsw"),
            ).fetchone()
            report[key]["pgvector-hnsw"] = {
                "build_seconds": round(pg.build_seconds, 3),
                "table_mb": round(float(table_mb), 1),
                "index_mb": round(float(index_mb), 1),
            }
            print(f"[{key}] pgvector    n={pg.size:,} build={pg.build_seconds:.2f}s "
                  f"(table {table_mb:.0f} MB + hnsw {index_mb:.0f} MB)")
            pg.close()
        else:
            print(f"[{key}] pgvector skipped (PGVECTOR_DSN not set)")

    config.RESULTS.mkdir(exist_ok=True)
    (config.RESULTS / "index_build.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
