"""Is this image fit to measure? Four explainable checks.

Automated microscopes take thousands of frames; some are out of focus, unevenly
lit, over-exposed or nearly empty of contrast. A confluence number from such a
frame is silently wrong, so each image gets four scores and a flag when a
score falls outside the range seen on good images:

``sharpness``
    Energy of fine detail (variance of the Laplacian, a second-derivative
    filter) relative to overall contrast. Defocus blurs fine detail first, so
    this drops sharply when the focus drifts.
``illumination_unevenness``
    How much the very-smoothed background varies across the field (coefficient
    of variation). High means one side is much brighter than the other.
``clipped_fraction``
    Fraction of pixels at the darkest or brightest possible value (camera
    saturation or a black region), where no measurement is possible.
``dynamic_range``
    Spread of grey levels (1st-99th percentile). Very low means a washed-out
    or nearly blank frame.

The flag thresholds are calibrated on images known to be good (the LIVECell
validation split): a score is flagged if it is worse than the 0.5th
percentile seen there (``calibrate``). They are therefore conservative and
microscope-specific: recalibrate on a few good frames from your own system.
The checks are validated only on *synthetic* defects (``phaseqc
usability-eval``); no public dataset of real labelled defects was found.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from phaseqc.scale import um_to_px

_EPS = 1e-6


@dataclass(frozen=True)
class UsabilityThresholds:
    """A score worse than these is flagged. Defaults: calibrated on LIVECell validation."""

    min_sharpness: float = 0.02
    max_illumination_unevenness: float = 0.08
    max_clipped_fraction: float = 0.01
    min_dynamic_range: float = 0.05

    def as_dict(self) -> dict:
        return asdict(self)


def scores(img: np.ndarray) -> dict[str, float]:
    """The four usability scores of a working-scale grey [0, 1] image."""
    x = img.astype(np.float32)
    p1, p99 = np.percentile(x, [1, 99])
    dyn = float(p99 - p1)
    lap = cv2.Laplacian(cv2.GaussianBlur(x, (0, 0), 0.7), cv2.CV_32F, ksize=3)
    sharp = float(lap.std() / max(dyn, _EPS))
    background = cv2.GaussianBlur(x, (0, 0), sigmaX=um_to_px(80.0), borderType=cv2.BORDER_REFLECT)
    m = 8  # ignore the border, where the reflected blur is least reliable
    inner = background[m:-m, m:-m] if min(x.shape) > 4 * m else background
    uneven = float(inner.std() / max(float(inner.mean()), _EPS))
    lo, hi = float(x.min()), float(x.max())
    clipped = float(np.mean(x <= 0.0) + np.mean(x >= 1.0)) if (lo <= 0.0 or hi >= 1.0) else 0.0
    return {
        "sharpness": sharp,
        "illumination_unevenness": uneven,
        "clipped_fraction": clipped,
        "dynamic_range": dyn,
    }


def check(img: np.ndarray, thresholds: UsabilityThresholds | None = None) -> dict:
    """Scores plus a list of human-readable problems (empty = usable)."""
    t = thresholds or UsabilityThresholds()
    s = scores(img)
    problems = []
    if s["sharpness"] < t.min_sharpness:
        problems.append("out of focus")
    if s["illumination_unevenness"] > t.max_illumination_unevenness:
        problems.append("uneven illumination")
    if s["clipped_fraction"] > t.max_clipped_fraction:
        problems.append("over- or under-exposed")
    if s["dynamic_range"] < t.min_dynamic_range:
        problems.append("very low contrast")
    return {**s, "usable": not problems, "problems": problems}


def calibrate(score_rows: list[dict[str, float]], quantile: float = 0.005) -> UsabilityThresholds:
    """Thresholds at the given tail quantile of scores from known-good images."""
    col = {k: np.array([r[k] for r in score_rows], float) for k in score_rows[0]}
    return UsabilityThresholds(
        min_sharpness=float(np.quantile(col["sharpness"], quantile)),
        max_illumination_unevenness=float(np.quantile(col["illumination_unevenness"], 1 - quantile)),
        max_clipped_fraction=max(0.01, float(np.quantile(col["clipped_fraction"], 1 - quantile))),
        min_dynamic_range=float(np.quantile(col["dynamic_range"], quantile)),
    )


# ---------------------------------------------------------------- synthetic defects


def defocus(img: np.ndarray, sigma_um: float) -> np.ndarray:
    """Simulate defocus as a Gaussian blur (a first-order model of an out-of-focus image)."""
    return cv2.GaussianBlur(img, (0, 0), sigmaX=um_to_px(sigma_um)).astype(np.float32)


def illumination_gradient(img: np.ndarray, strength: float) -> np.ndarray:
    """Multiply by a left-to-right ramp from (1 - strength) to (1 + strength)."""
    ramp = np.linspace(1 - strength, 1 + strength, img.shape[1], dtype=np.float32)[None, :]
    return np.clip(img * ramp, 0, 1).astype(np.float32)


def overexpose(img: np.ndarray, gain: float) -> np.ndarray:
    """Multiply brightness by ``gain`` and clip, as a saturated camera would."""
    return np.clip(img * gain, 0, 1).astype(np.float32)


def wash_out(img: np.ndarray, contrast: float) -> np.ndarray:
    """Shrink contrast around the mean to ``contrast`` of the original."""
    m = float(img.mean())
    return (m + (img - m) * contrast).astype(np.float32)


DEFECTS = {
    "defocus": (defocus, (1.5, 3.0, 6.0)),
    "illumination_gradient": (illumination_gradient, (0.1, 0.2, 0.4)),
    "overexpose": (overexpose, (1.5, 2.0, 3.0)),
    "wash_out": (wash_out, (0.3, 0.15, 0.05)),
}
