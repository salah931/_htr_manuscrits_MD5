"""Tests de la chaîne de prétraitement (Phase 2) — formes, types, plages, déskew."""

import numpy as np

from htr.preprocessing.pipeline import (
    PreprocessConfig,
    _rotate,
    apply_clahe,
    binarize_sauvola,
    denoise,
    deskew,
    estimate_skew_angle,
    preprocess,
    to_grayscale,
)

CONFIG = PreprocessConfig()


def _striped(h: int = 200, w: int = 200) -> np.ndarray:
    """Image niveaux de gris : barres noires horizontales sur fond blanc (≈ lignes)."""
    img = np.full((h, w), 255, np.uint8)
    for y in range(20, h - 10, 20):
        img[y : y + 5, 10 : w - 10] = 0
    return img


# --- formes / types / plages --------------------------------------------

def test_to_grayscale_reduces_channels():
    rgb = np.zeros((10, 12, 3), np.uint8)
    gray = to_grayscale(rgb)
    assert gray.shape == (10, 12)


def test_clahe_preserves_shape_and_dtype():
    rgb = (np.random.rand(40, 50, 3) * 255).astype(np.uint8)
    out = apply_clahe(rgb, CONFIG)
    assert out.shape == rgb.shape
    assert out.dtype == np.uint8


def test_sauvola_is_binary_uint8():
    gray = (np.random.rand(60, 60) * 255).astype(np.uint8)
    out = binarize_sauvola(gray, CONFIG)
    assert out.dtype == np.uint8
    assert out.shape == gray.shape
    assert set(np.unique(out)).issubset({0, 255})


def test_denoise_preserves_shape_and_binary():
    binary = (np.random.rand(60, 60) > 0.5).astype(np.uint8) * 255
    out = denoise(binary, CONFIG)
    assert out.shape == binary.shape
    assert set(np.unique(out)).issubset({0, 255})


# --- déskew --------------------------------------------------------------

def test_estimate_skew_corrects_known_angle():
    rotated = _rotate(_striped(), 6.0, border=255)  # on incline volontairement de +6°
    angle = estimate_skew_angle(rotated, limit=15, step=0.5)
    assert abs(angle + 6.0) < 2.0  # la correction doit être ≈ -6°


def test_deskew_returns_image_and_angle():
    img = _striped()
    out, angle = deskew(img, CONFIG)
    assert out.shape == img.shape
    assert isinstance(angle, float)


# --- orchestration -------------------------------------------------------

def test_preprocess_returns_all_stages():
    rgb = (np.random.rand(80, 80, 3) * 255).astype(np.uint8)
    stages = preprocess(rgb, CONFIG)
    assert set(stages) == {"original", "deskewed", "clahe", "sauvola", "denoised", "skew_angle"}
    assert stages["denoised"].dtype == np.uint8
    assert set(np.unique(stages["sauvola"])).issubset({0, 255})
