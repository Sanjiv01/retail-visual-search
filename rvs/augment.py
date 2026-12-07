"""Phone-photo corruptions used by the robustness benchmark.

Each function takes and returns a PIL RGB image and is deterministic for a
given seed, so the benchmark is reproducible image-for-image.
"""
from __future__ import annotations

import io
from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def center_crop(img: Image.Image, keep: float = 0.6, seed: int = 0) -> Image.Image:
    """Zoomed-in shot: keep the central `keep` fraction of each side."""
    w, h = img.size
    cw, ch = int(w * keep), int(h * keep)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def offset_crop(img: Image.Image, keep: float = 0.6, seed: int = 0) -> Image.Image:
    """Badly framed shot: a `keep`-sized window pushed toward a random corner."""
    rng = np.random.default_rng(seed)
    w, h = img.size
    cw, ch = int(w * keep), int(h * keep)
    left = int(rng.choice([0.0, 1.0]) * (w - cw))
    top = int(rng.choice([0.0, 1.0]) * (h - ch))
    return img.crop((left, top, left + cw, top + ch))


def rotate(img: Image.Image, degrees: float = 15, seed: int = 0) -> Image.Image:
    """Tilted phone. Sign is randomised; corners are filled with a mid grey."""
    rng = np.random.default_rng(seed)
    sign = 1 if rng.random() < 0.5 else -1
    return img.rotate(sign * degrees, resample=Image.BICUBIC, expand=True, fillcolor=(124, 124, 124))


def rotate90(img: Image.Image, seed: int = 0) -> Image.Image:
    """Photo taken (or stored) sideways."""
    rng = np.random.default_rng(seed)
    return img.transpose(Image.ROTATE_90 if rng.random() < 0.5 else Image.ROTATE_270)


def glare(img: Image.Image, strength: float = 1.0, seed: int = 0) -> Image.Image:
    """Specular highlight from store lighting on glossy packaging.

    A soft elliptical hotspot is screened over the image. Its core clips to pure
    white (the detail underneath is gone, as with a real reflection) and it
    covers roughly a fifth of the frame, landing somewhere on the product.
    """
    rng = np.random.default_rng(seed)
    w, h = img.size
    arr = np.asarray(img, dtype=np.float32) / 255.0
    cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
    rx, ry = rng.uniform(0.32, 0.46) * w, rng.uniform(0.16, 0.26) * h
    theta = rng.uniform(0, np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    u = (dx * np.cos(theta) + dy * np.sin(theta)) / rx
    v = (-dx * np.sin(theta) + dy * np.cos(theta)) / ry
    mask = np.clip(np.exp(-(u**2 + v**2) * 1.3) * 1.6 * strength, 0, 1)[..., None]
    out = 1.0 - (1.0 - arr) * (1.0 - mask)          # screen blend; mask == 1 -> blown out
    out = out * 0.88 + 0.12                          # veiling flare lifts the blacks
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def blur(img: Image.Image, radius: float = 2.5, seed: int = 0) -> Image.Image:
    """Out-of-focus / motion-shake approximation."""
    return img.filter(ImageFilter.GaussianBlur(radius))


def low_light(img: Image.Image, seed: int = 0) -> Image.Image:
    """Dim aisle: under-exposed, noisy, heavily JPEG-compressed."""
    rng = np.random.default_rng(seed)
    img = ImageEnhance.Brightness(img).enhance(0.45)
    arr = np.asarray(img, dtype=np.float32)
    arr = arr + rng.normal(0, 12, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=25)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def perspective(img: Image.Image, amount: float = 0.18, seed: int = 0) -> Image.Image:
    """Shot from an angle: keystone the image toward one side."""
    rng = np.random.default_rng(seed)
    w, h = img.size
    d = amount * h
    if rng.random() < 0.5:   # left edge further away
        src = [(0, d), (w, 0), (w, h), (0, h - d)]
    else:                    # right edge further away
        src = [(0, 0), (w, d), (w, h - d), (0, h)]
    dst = [(0, 0), (w, 0), (w, h), (0, h)]
    coeffs = _perspective_coeffs(dst, src)
    return img.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=(124, 124, 124))


def _perspective_coeffs(src_pts, dst_pts):
    """Solve the 8 coefficients PIL wants for mapping output->input coordinates."""
    a = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    b = np.array(dst_pts, dtype=np.float64).reshape(8)
    return np.linalg.solve(np.array(a, dtype=np.float64), b).tolist()


# name -> (label for charts, function). Order is the order shown in the report.
CORRUPTIONS: dict[str, tuple[str, Callable[..., Image.Image]]] = {
    "crop_center": ("Centre crop 60%", center_crop),
    "crop_offset": ("Off-centre crop 60%", offset_crop),
    "rotate_15": ("Rotate 15°", rotate),
    "rotate_90": ("Rotate 90°", rotate90),
    "glare": ("Glare hotspot", glare),
    "blur": ("Blur", blur),
    "low_light": ("Low light + JPEG", low_light),
    "perspective": ("Perspective skew", perspective),
}


def apply(name: str, img: Image.Image, seed: int = 0) -> Image.Image:
    return CORRUPTIONS[name][1](img.convert("RGB"), seed=seed)
