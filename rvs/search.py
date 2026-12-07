"""Query-time engine: image -> embedding -> index -> ranked products.

Used by the web app. Loads the saved gallery embeddings, opens (or builds) every
index backend, and times the two stages of a query separately.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import config
from .indexes import FaissFlatIndex, FaissHNSWIndex, PgVectorIndex, pg_table
from .models import Embedder


@dataclass
class Hit:
    rank: int
    score: float
    idx: int
    name: str
    brand: str
    aisle: str
    code: str
    image_path: Path
    product_url: str


@dataclass
class SearchResult:
    hits: list[Hit]
    model: str
    backend: str
    embed_ms: float
    search_ms: float
    n_indexed: int
    dim: int

    @property
    def total_ms(self) -> float:
        return self.embed_ms + self.search_ms


class SearchEngine:
    def __init__(self, artifacts: Path = config.ARTIFACTS, dsn: str = config.PGVECTOR_DSN,
                 models: list[str] | None = None, device: str | None = None, log=print):
        self.artifacts = Path(artifacts)
        self.meta = pd.read_parquet(self.artifacts / "metadata.parquet")
        self.model_keys = models or list(config.MODELS)
        self.embedders: dict[str, Embedder] = {}
        self.indexes: dict[str, dict[str, object]] = {}
        self._pg_lock = threading.Lock()
        self.pg_error: str | None = None

        for key in self.model_keys:
            spec = config.MODELS[key]
            t0 = time.perf_counter()
            self.embedders[key] = Embedder(key, device=device)
            vecs = np.load(self.artifacts / "embeddings" / f"{key}_gallery.npy")
            assert len(vecs) == len(self.meta), "embeddings and metadata are out of sync"
            idx_dir = self.artifacts / "indexes"
            flat_p, hnsw_p = idx_dir / f"{key}_flat.faiss", idx_dir / f"{key}_hnsw.faiss"
            backends: dict[str, object] = {
                "faiss-flat": FaissFlatIndex.load(flat_p) if flat_p.exists() else FaissFlatIndex(spec.dim).build(vecs),
                "faiss-hnsw": FaissHNSWIndex.load(hnsw_p) if hnsw_p.exists() else FaissHNSWIndex(spec.dim).build(vecs),
            }
            if dsn and self.pg_error is None:
                try:
                    pg = PgVectorIndex(dsn, pg_table(key), spec.dim, mode="hnsw")
                    if not pg.exists() or pg.size != len(vecs):
                        pg.build(vecs)
                    backends["pgvector-hnsw"] = pg
                except Exception as exc:  # database optional: degrade to FAISS only
                    self.pg_error = f"{type(exc).__name__}: {exc}"
                    log(f"pgvector unavailable, continuing with FAISS only ({self.pg_error})")
            self.indexes[key] = backends
            # Warm up: the first forward pass and the first query on each backend pay one-off
            # costs (CUDA/MKL init, Postgres plan cache) that should not land on a user.
            probe = self.embedders[key].embed([Image.new("RGB", (224, 224), (127, 127, 127))])
            for index in backends.values():
                index.search(probe, config.TOP_K)
            log(f"[{key}] ready: {len(vecs):,} x {spec.dim}-d, backends={list(backends)} "
                f"({time.perf_counter() - t0:.1f}s)")

    @property
    def backend_names(self) -> list[str]:
        return list(next(iter(self.indexes.values())))

    @property
    def device(self) -> str:
        return next(iter(self.embedders.values())).device

    def embed(self, image: Image.Image, model: str) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        vec = self.embedders[model].embed([image])
        return vec, (time.perf_counter() - t0) * 1e3

    def search(self, image: Image.Image, model: str = "siglip", backend: str = "faiss-hnsw",
               k: int = config.TOP_K) -> SearchResult:
        vec, embed_ms = self.embed(image, model)
        index = self.indexes[model][backend]
        t0 = time.perf_counter()
        if isinstance(index, PgVectorIndex):
            with self._pg_lock:           # one shared connection
                scores, ids = index.search(vec, k)
        else:
            scores, ids = index.search(vec, k)
        search_ms = (time.perf_counter() - t0) * 1e3

        hits = []
        for rank, (score, idx) in enumerate(zip(scores[0], ids[0]), start=1):
            if idx < 0:
                continue
            row = self.meta.iloc[int(idx)]
            hits.append(Hit(rank, float(score), int(idx), row["name"], row.brand, row.aisle, row.code,
                            self.artifacts / "images" / row.image, row.product_url))
        return SearchResult(hits, model, backend, embed_ms, search_ms, len(self.meta), config.MODELS[model].dim)
