import numpy as np
import pytest
from PIL import Image

from rvs import augment


@pytest.fixture
def img():
    rng = np.random.default_rng(1)
    return Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))


@pytest.mark.parametrize("name", list(augment.CORRUPTIONS))
def test_corruption_is_valid_and_deterministic(name, img):
    a, b = augment.apply(name, img, seed=5), augment.apply(name, img, seed=5)
    assert a.mode == "RGB" and min(a.size) >= 100
    assert np.array_equal(np.asarray(a), np.asarray(b))
    if name != "rotate_90":
        assert a.size != img.size or not np.array_equal(np.asarray(a), np.asarray(img))


def test_crops_keep_requested_fraction(img):
    assert augment.center_crop(img, 0.6).size == (240, 180)
    assert augment.offset_crop(img, 0.6, seed=3).size == (240, 180)


def test_glare_only_brightens(img):
    out = np.asarray(augment.glare(img, seed=2), dtype=np.int16)
    assert (out >= np.asarray(img, dtype=np.int16) - 1).all()
