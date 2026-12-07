"""Index backends must agree with brute force on the same unit-norm vectors."""
import os

import numpy as np
import pytest

from rvs.indexes import FaissFlatIndex, FaissHNSWIndex, PgVectorIndex


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 64)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = x[:50] + 0.05 * rng.normal(size=(50, 64)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return x, q


def brute_force(x, q, k):
    sims = q @ x.T
    ids = np.argsort(-sims, axis=1)[:, :k]
    return np.take_along_axis(sims, ids, axis=1), ids


def test_flat_is_exact_cosine(data):
    x, q = data
    scores, ids = FaissFlatIndex(64).build(x).search(q, 10)
    ref_scores, ref_ids = brute_force(x, q, 10)
    assert (ids == ref_ids).all()
    assert np.allclose(scores, ref_scores, atol=1e-5)
    assert (ids[:, 0] == np.arange(50)).all()        # each query is a jittered copy of row i


def test_hnsw_matches_flat(data):
    x, q = data
    _, exact = FaissFlatIndex(64).build(x).search(q, 10)
    scores, ids = FaissHNSWIndex(64).build(x).search(q, 10)
    overlap = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids, exact)])
    assert overlap >= 0.95
    assert (np.diff(scores, axis=1) <= 1e-6).all()   # sorted by descending similarity


def test_save_load_roundtrip(data, tmp_path):
    x, q = data
    idx = FaissHNSWIndex(64).build(x)
    idx.save(tmp_path / "h.faiss")
    again = FaissHNSWIndex.load(tmp_path / "h.faiss")
    assert again.size == len(x)
    assert (again.search(q, 5)[1] == idx.search(q, 5)[1]).all()


@pytest.mark.skipif(not os.environ.get("PGVECTOR_DSN"), reason="PGVECTOR_DSN not set")
def test_pgvector_matches_flat(data):
    x, q = data
    dsn = os.environ["PGVECTOR_DSN"]
    ref_scores, ref_ids = brute_force(x, q, 10)
    hnsw = PgVectorIndex(dsn, "rvs_pytest", 64, "hnsw").build(x)
    exact = PgVectorIndex(dsn, "rvs_pytest", 64, "exact")
    try:
        scores, ids = exact.search(q, 10)
        assert (ids == ref_ids).all()
        assert np.allclose(scores, ref_scores, atol=1e-4)
        _, ann = hnsw.search(q, 10)
        assert np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ann, ref_ids)]) >= 0.95
        plan = " ".join(r[0] for r in hnsw.conn.execute(
            "EXPLAIN SELECT id FROM rvs_pytest ORDER BY embedding <=> %s LIMIT 10", (q[0],)).fetchall())
        assert "rvs_pytest_hnsw" in plan             # the ANN index is actually used
    finally:
        hnsw.conn.execute("DROP TABLE IF EXISTS rvs_pytest")
        hnsw.close(), exact.close()
