"""Image embedders: CLIP, SigLIP 2 and DINOv2 behind one interface.

Only the vision tower of each model is loaded (no text encoder), and every
embedding is L2-normalised so that inner product == cosine similarity.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image, ImageOps

from .config import MODELS, ModelSpec


def to_rgb(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation (phone uploads) and flatten to RGB."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        return bg
    return img.convert("RGB")


class Embedder:
    def __init__(self, key: str, device: str | None = None):
        import transformers
        from transformers import (
            AutoImageProcessor,
            AutoModel,
            CLIPVisionModelWithProjection,
            SiglipVisionModel,
        )

        transformers.logging.set_verbosity_error()      # silence the "unused text-tower weights" report
        self.spec: ModelSpec = MODELS[key]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(self.spec.hf_id)
        if self.spec.family == "clip":
            model = CLIPVisionModelWithProjection.from_pretrained(self.spec.hf_id)
        elif self.spec.family == "siglip":
            model = SiglipVisionModel.from_pretrained(self.spec.hf_id)
        else:
            model = AutoModel.from_pretrained(self.spec.hf_id)
        self.model = model.eval().to(self.device)

    @torch.inference_mode()
    def embed(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Embed PIL images -> (n, dim) float32, unit-norm rows."""
        images = [to_rgb(im) for im in images]
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        if self.spec.family == "clip":
            feats = out.image_embeds          # projected CLS, 512-d
        else:
            feats = out.pooler_output         # SigLIP: attention-pooled; DINOv2: CLS
        feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy().astype(np.float32)

    def embed_batched(self, images: Iterable[Image.Image], batch_size: int = 64) -> np.ndarray:
        chunks, batch = [], []
        for im in images:
            batch.append(im)
            if len(batch) == batch_size:
                chunks.append(self.embed(batch))
                batch = []
        if batch:
            chunks.append(self.embed(batch))
        return np.concatenate(chunks) if chunks else np.zeros((0, self.spec.dim), np.float32)
