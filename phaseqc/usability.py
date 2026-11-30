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

Two ways to decide what "outside the normal range" means:

* **Batch comparison (default).** Each image is compared with the other images
  of the same folder: a score is flagged when it is a clear outlier in the bad
  direction (modified z-score beyond 3.5, the cut-off of Iglewicz & Hoaglin
  1993, computed from the median and median absolute deviation). This needs no
  setup and adapts to any microscope, because "normal" is learned from the run
  itself. Scores are compared on a log scale: they are ratios (halving the
  contrast is the same-size change whatever the starting level), and a score
  bounded at zero could otherwise never look extreme in a varied batch. It cannot catch a problem that affects every image of the folder.
* **Fixed thresholds.** A score is flagged if it is worse than the 0.5th
  percentile seen on known-good images (``calibrate``). The defaults come from
  LIVECell validation and do **not** transfer to other microscopes (they flag
  every good Glioma C6 image), so calibrate on a few good frames from your own
  system (``phaseqc usability-calibrate``).

Clipping is always judged against an absolute limit (1% of pixels), because a
saturated pixel carries no information whatever the rest of the batch looks
like. The checks are validated only on *synthetic* defects (``phaseqc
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
    """A score worse than these is flagged.

    Defaults: calibrated on LIVECell validation (``phaseqc usability-eval``,
    570 images). Valid for that instrument only; see the module docstring.
    """

    min_sharpness: float = 0.359
    max_illumination_unevenness: float = 0.0067
    max_clipped_fraction: float = 0.01
    min_dynamic_range: float = 0.089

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


#: Which direction is bad for each batch-compared score (+1: high is bad, -1: low is bad).
BATCH_SCORES = {"sharpness": -1, "illumination_unevenness": 1, "dynamic_range": -1}
BATCH_Z = 3.5  # modified z-score cut-off, Iglewicz & Hoaglin (1993)
BATCH_LOG_FLOOR = 0.05  # MAD floor in log units (~5%), so a near-identical batch is not hair-trigger
MIN_BATCH = 5
PROBLEM_TEXT = {
    "sharpness": "out of focus",
    "illumination_unevenness": "uneven illumination",
    "clipped_fraction": "over- or under-exposed",
    "dynamic_range": "very low contrast",
}


def _log(x: float) -> float:
    return float(np.log(max(x, _EPS)))


def batch_reference(score_rows: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    """Median and robust spread (MAD) of each log score across a batch of images."""
    if len(score_rows) < MIN_BATCH:
        raise ValueError(f"batch comparison needs at least {MIN_BATCH} images, got {len(score_rows)}")
    ref = {}
    for k in BATCH_SCORES:
        v = np.array([_log(r[k]) for r in score_rows])
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        ref[k] = (med, max(mad, BATCH_LOG_FLOOR))
    return ref


def batch_problems(
    s: dict[str, float], ref: dict[str, tuple[float, float]], max_clipped_fraction: float = 0.01
) -> list[str]:
    """Problems of one image's scores ``s`` relative to a batch reference."""
    problems = []
    for k, sign in BATCH_SCORES.items():
        med, mad = ref[k]
        if sign * 0.6745 * (_log(s[k]) - med) / mad > BATCH_Z:
            problems.append(PROBLEM_TEXT[k])
    if s["clipped_fraction"] > max_clipped_fraction:
        problems.append(PROBLEM_TEXT["clipped_fraction"])
    return [p for p in PROBLEM_TEXT.values() if p in problems]


def threshold_problems(s: dict[str, float], t: UsabilityThresholds) -> list[str]:
    problems = []
    if s["sharpness"] < t.min_sharpness:
        problems.append(PROBLEM_TEXT["sharpness"])
    if s["illumination_unevenness"] > t.max_illumination_unevenness:
        problems.append(PROBLEM_TEXT["illumination_unevenness"])
    if s["clipped_fraction"] > t.max_clipped_fraction:
        problems.append(PROBLEM_TEXT["clipped_fraction"])
    if s["dynamic_range"] < t.min_dynamic_range:
        problems.append(PROBLEM_TEXT["dynamic_range"])
    return problems


def check_batch(score_rows: list[dict[str, float]]) -> list[list[str]]:
    """Batch comparison for a whole folder: one problem list per image."""
    ref = batch_reference(score_rows)
    return [batch_problems(s, ref) for s in score_rows]


def check(img: np.ndarray, thresholds: UsabilityThresholds | None = None) -> dict:
    """Scores plus problems against fixed thresholds (empty = usable)."""
    s = scores(img)
    problems = threshold_problems(s, thresholds or UsabilityThresholds())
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
