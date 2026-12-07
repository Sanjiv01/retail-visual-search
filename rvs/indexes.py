"""Vector index backends behind one interface.

    index.build(vectors)                 # (n, d) float32, unit-norm rows
    scores, ids = index.search(q, k)     # q: (m, d) -> (m, k) cosine scores, row ids

Backends
--------
faiss-flat      exact brute force (IndexFlatIP). The recall ceiling.
faiss-hnsw      in-process graph ANN (IndexHNSWFlat, inner product).
pgvector-exact  Postgres sequential scan with the `<=>` cosine operator.
pgvector-hnsw   Postgres HNSW index (vector_cosine_ops).

Vectors are unit-norm everywhere, so inner product == cosine similarity and all
four backends return directly comparable scores.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import config


class FaissFlatIndex:
    name = "faiss-flat"
    label = "FAISS Flat (exact)"

    def __init__(self, dim: int):
        import faiss

        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.build_seconds = 0.0

    def build(self, vectors: np.ndarray) -> "FaissFlatIndex":
        t0 = time.perf_counter()
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.build_seconds = time.perf_counter() - t0
        return self

    def search(self, q: np.ndarray, k: int = config.TOP_K):
        scores, ids = self.index.search(np.ascontiguousarray(q, dtype=np.float32), k)
        return scores, ids

    def save(self, path: Path) -> None:
        import faiss

        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path: Path) -> "FaissFlatIndex":
        import faiss

        index = faiss.read_index(str(path))
        self = cls.__new__(cls)
        self.dim, self.index, self.build_seconds = index.d, index, 0.0
        return self

    @property
    def size(self) -> int:
        return self.index.ntotal


class FaissHNSWIndex(FaissFlatIndex):
    name = "faiss-hnsw"
    label = "FAISS HNSW"

    def __init__(
        self,
        dim: int,
        m: int = config.HNSW_M,
        ef_construction: int = config.HNSW_EF_CONSTRUCTION,
        ef_search: int = config.HNSW_EF_SEARCH,
    ):
        import faiss

        self.dim = dim
        self.index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction
        self.index.hnsw.efSearch = ef_search
        self.build_seconds = 0.0

    @classmethod
    def load(cls, path: Path, ef_search: int = config.HNSW_EF_SEARCH) -> "FaissHNSWIndex":
        self = super().load(path)
        self.index.hnsw.efSearch = ef_search
        return self


class PgVectorIndex:
    """pgvector table + optional HNSW index, queried over a persistent connection.

    `mode="hnsw"` uses the ANN index; `mode="exact"` disables index scans on the
    session so the planner falls back to an exact sequential scan of the same table.
    """

    def __init__(self, dsn: str, table: str, dim: int, mode: str = "hnsw"):
        import psycopg
        from pgvector.psycopg import register_vector

        assert mode in ("hnsw", "exact")
        assert table.replace("_", "").isalnum(), "table name must be a plain identifier"
        self.dsn, self.table, self.dim, self.mode = dsn, table, dim, mode
        self.name = f"pgvector-{mode}"
        self.label = "pgvector HNSW" if mode == "hnsw" else "pgvector exact"
        self.build_seconds = 0.0
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        if mode == "hnsw":
            self.conn.execute(f"SET hnsw.ef_search = {int(config.PG_HNSW_EF_SEARCH)}")
        else:
            self.conn.execute("SET enable_indexscan = off")
            self.conn.execute("SET enable_bitmapscan = off")
        # `<=>` is cosine distance; ordering by it lets the HNSW index serve the query.
        self._sql = (
            f"SELECT id, 1 - (embedding <=> %s) AS score "
            f"FROM {self.table} ORDER BY embedding <=> %s LIMIT %s"
        )

    def exists(self) -> bool:
        row = self.conn.execute("SELECT to_regclass(%s)", (self.table,)).fetchone()
        return row[0] is not None

    def build(self, vectors: np.ndarray) -> "PgVectorIndex":
        """(Re)create the table, bulk-load with binary COPY, then build HNSW."""
        t0 = time.perf_counter()
        cur = self.conn.cursor()
        cur.execute(f"DROP TABLE IF EXISTS {self.table}")
        cur.execute(f"CREATE TABLE {self.table} (id integer PRIMARY KEY, embedding vector({self.dim}))")
        with cur.copy(f"COPY {self.table} (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["int4", "vector"])
            for i, v in enumerate(vectors):
                copy.write_row((i, v))
        # Index after load: one bulk graph build is far faster than incremental inserts.
        cur.execute("SET maintenance_work_mem = '512MB'")
        cur.execute(
            f"CREATE INDEX {self.table}_hnsw ON {self.table} USING hnsw (embedding vector_cosine_ops) "
            f"WITH (m = {int(config.PG_HNSW_M)}, ef_construction = {int(config.PG_HNSW_EF_CONSTRUCTION)})"
        )
        cur.execute(f"ANALYZE {self.table}")
        self.build_seconds = time.perf_counter() - t0
        return self

    def search(self, q: np.ndarray, k: int = config.TOP_K):
        q = np.atleast_2d(np.asarray(q, dtype=np.float32))
        scores = np.full((len(q), k), -1.0, dtype=np.float32)
        ids = np.full((len(q), k), -1, dtype=np.int64)
        for i, v in enumerate(q):
            rows = self.conn.execute(self._sql, (v, v, k), prepare=True).fetchall()
            for j, (rid, score) in enumerate(rows):
                ids[i, j], scores[i, j] = rid, score
        return scores, ids

    @property
    def size(self) -> int:
        return self.conn.execute(f"SELECT count(*) FROM {self.table}").fetchone()[0]

    def close(self) -> None:
        self.conn.close()


def pg_table(model_key: str) -> str:
    return f"items_{model_key}"
