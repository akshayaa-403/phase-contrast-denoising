"""Tests for counting/growth helpers, usability checks and folder analysis (no downloaded data)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from phaseqc.analyze import analyze_folder
from phaseqc.counts import doubling_time, fit_logistic, logistic, time_to_reach
from phaseqc.usability import DEFECTS, UsabilityThresholds, calibrate, check, check_batch, scores


def textured_image(seed: int = 0, size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(size=(size, size)).astype(np.float32), (0, 0), 1.0)
    return np.clip(0.5 + 0.2 * noise, 0, 1).astype(np.float32)


def test_doubling_time_exact():
    t = np.arange(0, 48, 4.0)
    counts = 100 * 2 ** (t / 20.0)
    assert doubling_time(t, counts, max_fraction=1.0) == pytest.approx(20.0, rel=1e-6)


def test_doubling_time_degenerate():
    assert math.isnan(doubling_time([0, 1], [10, 20]))
    assert math.isnan(doubling_time([0, 1, 2, 3], [10, 10, 10, 10]))


def test_logistic_fit_and_forecast():
    t = np.linspace(0, 96, 25)
    y = logistic(t, 5.0, 95.0, 0.08)
    fit = fit_logistic(t, y)
    assert fit is not None and fit["k"] == pytest.approx(95.0, rel=0.02)
    t80 = time_to_reach(fit, 80.0)
    assert logistic(t80, fit["n0"], fit["k"], fit["r"]) == pytest.approx(80.0, rel=0.01)
    assert time_to_reach(fit, 99.0) == math.inf


def test_usability_scores_respond_to_defects():
    img = textured_image()
    base = scores(img)
    assert scores(DEFECTS["defocus"][0](img, 6.0))["sharpness"] < base["sharpness"]
    uneven = scores(DEFECTS["illumination_gradient"][0](img, 0.4))["illumination_unevenness"]
    assert uneven > base["illumination_unevenness"]
    assert scores(DEFECTS["overexpose"][0](img, 3.0))["clipped_fraction"] > 0.1
    assert scores(DEFECTS["wash_out"][0](img, 0.05))["dynamic_range"] < base["dynamic_range"]


def test_calibrated_thresholds_flag_defects_not_clean_images():
    t = calibrate([scores(textured_image(i)) for i in range(20)], quantile=0.0)
    assert check(textured_image(99), t)["usable"]
    assert "out of focus" in check(DEFECTS["defocus"][0](textured_image(5), 6.0), t)["problems"]
    assert "over- or under-exposed" in check(DEFECTS["overexpose"][0](textured_image(5), 3.0), t)["problems"]
    assert isinstance(UsabilityThresholds().as_dict(), dict)


def test_analyze_folder(tmp_path):
    # Frames generated like real phase contrast: textured cells of some optical
    # thickness, high-pass filtered by the optics (dark bodies, bright halos).
    rng = np.random.default_rng(0)
    for i in range(6):
        f = np.zeros((128, 128), np.float32)
        for _ in range(5 + 6 * i):  # more cells in every frame
            y, x = rng.integers(10, 118, 2)
            cv2.circle(f, (int(x), int(y)), 7, 0.25, -1)
        f *= 1 + 0.2 * rng.normal(size=f.shape).astype(np.float32)
        img = 0.5 - (f - cv2.GaussianBlur(f, (0, 0), 4.0)) + rng.normal(0, 0.01, f.shape)
        cv2.imwrite(str(tmp_path / f"frame_{i:02d}.png"), (np.clip(img, 0, 1) * 255).astype(np.uint8))
    r = analyze_folder(tmp_path, pixel_size_um=1.243, interval_h=4.0)
    assert r["n_images"] == 6
    conf = [row["confluence_pct"] for row in r["images"]]
    assert conf[-1] > conf[0]
    assert [row["time_h"] for row in r["images"]] == [0, 4, 8, 12, 16, 20]


def _score_row(sharp=0.5, uneven=0.01, clipped=0.0, dyn=0.3):
    return {
        "sharpness": sharp,
        "illumination_unevenness": uneven,
        "clipped_fraction": clipped,
        "dynamic_range": dyn,
    }


def test_batch_rule_flags_only_outliers():
    rng = np.random.default_rng(0)
    rows = [_score_row(0.5 + rng.normal(0, 0.01), 0.01 + rng.normal(0, 5e-4)) for _ in range(10)]
    assert all(not p for p in check_batch(rows))
    rows[2] = _score_row(sharp=0.2)
    rows[5] = _score_row(uneven=0.05)
    probs = check_batch(rows)
    assert probs[2] == ["out of focus"]
    assert probs[5] == ["uneven illumination"]
    assert sum(bool(p) for p in probs) == 2


def test_batch_rule_is_scale_free():
    """Same relative pattern, different microscope-specific levels: same flags."""
    rows = [_score_row(0.5 + 0.01 * i) for i in range(8)] + [_score_row(0.2)]
    scaled = [{**r, "sharpness": r["sharpness"] * 0.1} for r in rows]
    assert check_batch(rows) == check_batch(scaled)


def test_batch_rule_needs_enough_images():
    with pytest.raises(ValueError):
        check_batch([_score_row()] * 4)
