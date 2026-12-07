"""Central configuration: paths, model registry, index hyper-parameters."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Everything the app needs at query time lives under ARTIFACTS (embeddings,
# metadata, gallery thumbnails). It is rebuilt by the scripts/ pipeline or
# downloaded from the Hugging Face Hub (see scripts/publish_index.py).
ARTIFACTS = Path(os.environ.get("RVS_ARTIFACTS", ROOT / "artifacts"))
DATA = Path(os.environ.get("RVS_DATA", ROOT / "data"))
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "img"

PGVECTOR_DSN = os.environ.get("PGVECTOR_DSN", "")
HUB_INDEX_REPO = os.environ.get("RVS_HUB_REPO", "sanjivsridhar01/retail-visual-search-index")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    label: str
    dim: int
    family: str  # clip | siglip | dinov2
    note: str


MODELS: dict[str, ModelSpec] = {
    "clip": ModelSpec(
        key="clip",
        hf_id="openai/clip-vit-base-patch32",
        label="CLIP ViT-B/32",
        dim=512,
        family="clip",
        note="Image-text contrastive (softmax). 88M-param vision tower, 32px patches.",
    ),
    "siglip": ModelSpec(
        key="siglip",
        hf_id="google/siglip2-base-patch16-224",
        label="SigLIP 2 B/16",
        dim=768,
        family="siglip",
        note="Image-text contrastive (sigmoid). 16px patches, reads pack text better.",
    ),
    "dinov2": ModelSpec(
        key="dinov2",
        hf_id="facebook/dinov2-base",
        label="DINOv2 ViT-B/14",
        dim=768,
        family="dinov2",
        note="Self-supervised, image-only. CLS token; strong on instance-level detail.",
    ),
}

# Index hyper-parameters, shared by the builder, the benchmark and the app.
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 64

PG_HNSW_M = 16
PG_HNSW_EF_CONSTRUCTION = 128
PG_HNSW_EF_SEARCH = 64

TOP_K = 10


def emb_path(model: str, split: str) -> Path:
    """Path of a saved, L2-normalised float32 embedding matrix."""
    return ARTIFACTS / "embeddings" / f"{model}_{split}.npy"
