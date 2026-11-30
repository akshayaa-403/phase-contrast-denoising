"""Unit tests that need no downloaded data (synthetic images and a tiny COCO file)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from phaseqc.cleanup import (
    METHODS,
    CleanupParams,
    background_level,
    clean,
    flatten_illumination,
    restore_thickness,
    suppress_halo,
)
from phaseqc.datasets import LAYOUT, load_dataset, parse_livecell_name, polygons_to_mask
from phaseqc.io import read_image, to_gray01
from phaseqc.metrics import cluster_bootstrap, confluence, dice
from phaseqc.scale import WORKING_UM_PER_PX, mask_to_working_scale, to_working_scale, um_to_px
from phaseqc.segment import FAST_SEGMENTERS, SEGMENTERS


def synthetic_phase_image(size: int = 256, gradient: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A dark disc (cell) with a bright ring (halo) on mid-grey, plus an optional illumination ramp."""
    yy, xx = np.mgrid[:size, :size]
    r = np.hypot(yy - size / 2, xx - size / 2)
    cell = r < size / 6
    img = np.full((size, size), 0.5, np.float32)
    # Real cytoplasm is granular (organelles, vesicles); a perfectly flat cell would
    # be invisible to texture-based methods, which is the shade-off failure itself.
    texture = np.random.default_rng(1).normal(0, 0.06, (size, size)).astype(np.float32)
    img[cell] = 0.35 + texture[cell]
    img[(r >= size / 6) & (r < size / 6 + 4)] = 0.75  # halo
    img *= 1.0 + gradient * (xx / size - 0.5)
    return np.clip(img, 0, 1).astype(np.float32), cell


def test_to_gray01_dtypes():
    assert to_gray01(np.full((4, 4), 255, np.uint8)).max() == pytest.approx(1.0)
    assert to_gray01(np.full((4, 4), 65535, np.uint16)).max() == pytest.approx(1.0)
    rgb = np.dstack([np.full((4, 4), 51, np.uint8)] * 3)
    assert to_gray01(rgb).shape == (4, 4)
    with pytest.raises(ValueError):
        to_gray01(np.zeros((2, 2, 2, 2)))


def test_read_image_roundtrip(tmp_path):
    arr = (np.arange(64, dtype=np.uint16).reshape(8, 8) * 1000).astype(np.uint16)
    p = tmp_path / "x.tif"
    cv2.imwrite(str(p), arr)
    out = read_image(p)
    assert out.dtype == np.float32 and out.shape == (8, 8)
    assert out.max() == pytest.approx(arr.max() / 65535)


def test_flatten_removes_ramp():
    yy, xx = np.mgrid[:200, :200]
    ramp = (0.3 + 0.4 * xx / 200).astype(np.float32)
    flat = flatten_illumination(ramp, sigma_px=30)
    centre = flat[50:150, 50:150]
    assert centre.std() < 0.1 * ramp[50:150, 50:150].std()


def model_phase_image(size: int = 256, radius: int = 50, halo_um: float = 6.0):
    """An image generated from the linear phase-contrast model the restoration inverts.

    A flat, slightly textured cell of optical thickness ~0.2 is high-pass filtered
    (thickness minus its blur), giving a faded interior and a bright halo.
    """
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:size, :size]
    cell = np.hypot(yy - size / 2, xx - size / 2) < radius
    f = (cell * (0.2 + 0.02 * rng.normal(size=(size, size)))).astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), um_to_px(halo_um))
    img = 0.5 - (f - blur) + rng.normal(0, 0.005, f.shape).astype(np.float32)
    return img.astype(np.float32), cell, f


def test_restoration_recovers_model_thickness():
    img, cell, f = model_phase_image()
    thickness, _ = restore_thickness(img, um_to_px(6.0), smoothness=0.03, iterations=20)
    assert thickness.min() >= 0
    assert np.corrcoef(thickness.ravel(), f.ravel())[0, 1] > 0.95


@pytest.mark.parametrize("ridge, min_dice", [(1e-4, 0.95), (1e-3, 0.7), (1e-2, 0.5)])
def test_restore_fixes_threshold_on_model_image(ridge, min_dice):
    """A weak ridge inverts the model almost perfectly; stronger ridges restore less but still help."""
    img, cell, _ = model_phase_image()
    out = clean(img, CleanupParams(method="restore", illumination_um=0, halo_um=6.0, ridge=ridge))
    raw_dice = dice(SEGMENTERS["threshold"](img), cell)
    assert raw_dice < 0.5  # shade-off defeats the raw threshold
    assert dice(SEGMENTERS["threshold"](out), cell) > max(min_dice, raw_dice)
    assert dice(SEGMENTERS["local_contrast"](out), cell) > dice(SEGMENTERS["local_contrast"](img), cell)


@pytest.mark.parametrize("method", METHODS)
def test_clean_methods_finite(method):
    img, _ = synthetic_phase_image(gradient=0.3)
    stages = clean(img, CleanupParams(method=method), return_stages=True)
    out = stages["out"]
    assert out.shape == img.shape and out.dtype == np.float32 and np.isfinite(out).all()
    assert 0 <= out.min() and out.max() <= 1
    if method == "restore":
        assert "thickness" in stages


def test_dehalo_reduces_ring():
    img, cell = synthetic_phase_image()
    out = suppress_halo(img, sigma_px=6.0, strength=1.0)
    ring = (~cell) & (cv2.dilate(cell.astype(np.uint8), np.ones((9, 9))) > 0)
    assert np.abs(out[ring] - 0.5).mean() < np.abs(img[ring] - 0.5).mean()


def test_background_level_survives_high_confluence():
    # 70% "cells": darker on average, with organelle texture at the scale of a few
    # pixels (it survives the light smoothing); 30% bare substrate at 0.5.
    rng = np.random.default_rng(0)
    texture = cv2.GaussianBlur(rng.normal(size=(100, 100)).astype(np.float32), (0, 0), 2.0)
    img = (0.35 + 0.6 * texture).astype(np.float32)
    img[:, :30] = 0.5
    assert background_level(img) == pytest.approx(0.5, abs=0.02)


def test_params_validation():
    with pytest.raises(ValueError):
        CleanupParams(method="magic")


def test_working_scale():
    img = np.zeros((100, 200), np.float32)
    assert to_working_scale(img, WORKING_UM_PER_PX).shape == (100, 200)
    assert to_working_scale(img, WORKING_UM_PER_PX / 2).shape == (50, 100)
    m = np.zeros((200, 200), bool)
    m[:100] = True
    assert confluence(mask_to_working_scale(m, WORKING_UM_PER_PX / 4)) == pytest.approx(0.5, abs=0.02)
    with pytest.raises(ValueError):
        to_working_scale(img, 0)


@pytest.mark.parametrize("name", FAST_SEGMENTERS)
def test_segmenters_find_the_cell(name):
    img, cell = synthetic_phase_image()
    rng = np.random.default_rng(0)
    img = np.clip(img + rng.normal(0, 0.01, img.shape).astype(np.float32), 0, 1)
    pred = SEGMENTERS[name](img)
    assert pred.dtype == bool and pred.shape == img.shape
    assert dice(pred, cell) > 0.5


def test_segmenters_blank_image():
    for name in FAST_SEGMENTERS:
        seg = SEGMENTERS[name]
        assert not seg(np.full((64, 64), 0.5, np.float32)).any()


def test_metrics():
    a = np.zeros((10, 10), bool)
    a[:5] = True
    assert confluence(a) == 0.5
    assert dice(a, a) == 1.0
    assert dice(a, ~a) == 0.0
    assert dice(np.zeros_like(a), np.zeros_like(a)) == 1.0


def test_cluster_bootstrap_groups():
    est, lo, hi = cluster_bootstrap([1, 1, 3, 3], ["a", "a", "b", "b"], n_boot=500)
    assert est == 2 and 1 <= lo <= hi <= 3
    est, lo, hi = cluster_bootstrap([1, 2], ["a", "a"])
    assert np.isnan(lo) and np.isnan(hi)


def test_polygons_to_mask():
    m = polygons_to_mask([[[2, 2, 7, 2, 7, 7, 2, 7]]], 10, 10)
    assert m[4, 4] == 1 and m[0, 0] == 0 and m.sum() == 36


def test_parse_livecell_name():
    meta = parse_livecell_name("A172_Phase_C7_1_01d12h30m_2.tif")
    assert meta == {"cell_type": "A172", "well": "C7", "position": 1, "time_h": 36.5, "crop": 2}
    with pytest.raises(ValueError):
        parse_livecell_name("not_a_livecell.tif")


def test_load_dataset_from_tiny_coco(tmp_path, monkeypatch):
    ann_rel, img_rel, _, _ = LAYOUT["evican-easy"]
    (tmp_path / img_rel).mkdir(parents=True)
    (tmp_path / ann_rel).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(tmp_path / img_rel / "1_HELA.jpg"), np.full((20, 30), 128, np.uint8))
    coco = {
        "images": [{"id": 1, "file_name": "1_HELA.jpg", "height": 20, "width": 30}],
        "categories": [{"id": 1, "name": "Cell"}, {"id": 2, "name": "Nucleus"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [[0, 0, 9, 0, 9, 9, 0, 9]]},
            {"id": 2, "image_id": 1, "category_id": 2, "segmentation": [[20, 10, 25, 10, 25, 15, 20, 15]]},
        ],
    }
    (tmp_path / ann_rel).write_text(json.dumps(coco))
    monkeypatch.setenv("PHASEQC_DATA", str(tmp_path))
    (s,) = list(load_dataset("evican-easy"))
    assert s.n_cells == 1  # the nucleus is not counted as a cell
    assert s.mask[:10, :10].all() and not s.mask[10:, 10:].any()
    assert s.meta == {"cell_line": "HELA", "pixel_size_um": 0.5}
    assert s.load_image().shape == (20, 30)


def test_tidy_size_rule_is_version_independent():
    """Specks of exactly MIN_AREA_PX pixels go, one pixel more stays (any scikit-image)."""
    from phaseqc.segment import MIN_AREA_PX, _tidy

    mask = np.zeros((40, 80), bool)
    mask[5, 5 : 5 + MIN_AREA_PX] = True  # exactly MIN_AREA_PX pixels
    mask[20, 5 : 5 + MIN_AREA_PX + 1] = True  # one more
    out = _tidy(mask)
    assert not out[5].any()
    assert out[20].sum() == MIN_AREA_PX + 1
