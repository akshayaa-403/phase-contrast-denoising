"""Fixed, unretrained segmenters: the downstream tools the clean-up should help.

The same settings run on raw and on cleaned images and on every dataset, so any
difference comes from the input. All operate on working-scale images
(:mod:`phaseqc.scale`), so their pixel sizes mean the same micrometres
everywhere.

* ``threshold``: the simplest tool. A pixel is cell if its brightness differs
  from the background level (darker cell body *or* brighter halo) by more than
  an Otsu-chosen amount.
* ``local_contrast``: the core of PHANTAST (Jaccard et al., Biotechnol. Bioeng.
  2014), a published confluence tool. Cells are textured, substrate is smooth:
  a pixel is cell if local standard deviation / local mean exceeds ``epsilon``.
  PHANTAST's own halo correction is not included, so this measures what our
  clean-up adds to the uncorrected method.
* ``cellpose``: Cellpose 3 ``cyto3`` (Stringer & Pachitariu, Nat. Methods
  2025), a deep-learning generalist. It was trained on many datasets including
  LIVECell, so LIVECell is in-distribution for it and Glioma C6 is not. It also
  returns individual cells, which we use for counting.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import lru_cache

import cv2
import numpy as np
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_holes, remove_small_objects

from phaseqc.cleanup import background_level

_EPS = 1e-6
MIN_AREA_PX = 30  # ~46 um^2 at the working scale: smaller than any cell, larger than dust specks


# scikit-image 0.26 renamed the size arguments (max_size removes sizes <= max_size;
# the old area_threshold / min_size removed sizes < the value). Python 3.10 only
# gets the older releases, so pass the equivalent old argument there.
_NEW_SIZE_API = "max_size" in inspect.signature(remove_small_objects).parameters


def _drop_holes(mask: np.ndarray, max_size: int) -> np.ndarray:
    if _NEW_SIZE_API:
        return remove_small_holes(mask, max_size=max_size)
    return remove_small_holes(mask, area_threshold=max_size + 1)


def _drop_specks(mask: np.ndarray, max_size: int) -> np.ndarray:
    if _NEW_SIZE_API:
        return remove_small_objects(mask, max_size=max_size)
    return remove_small_objects(mask, min_size=max_size + 1)


def _tidy(mask: np.ndarray, min_area: int = MIN_AREA_PX) -> np.ndarray:
    """Fill small holes and drop specks of at most ``min_area`` pixels."""
    return _drop_specks(_drop_holes(mask, min_area * 4), min_area)


def threshold(img: np.ndarray, smooth_sigma: float = 2.0) -> np.ndarray:
    """Otsu threshold on the smoothed absolute deviation from the background level."""
    deviation = cv2.GaussianBlur(np.abs(img - background_level(img)), (0, 0), sigmaX=smooth_sigma)
    if float(deviation.max() - deviation.min()) < _EPS:
        return np.zeros(img.shape, bool)
    return _tidy(deviation > threshold_otsu(deviation))


def local_contrast(img: np.ndarray, sigma: float = 1.4, epsilon: float = 0.06) -> np.ndarray:
    """PHANTAST-style local contrast, defaults from Jaccard et al. 2014 (their images ~1 um/px)."""
    mean = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
    mean_sq = cv2.GaussianBlur(img * img, (0, 0), sigmaX=sigma)
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    return _tidy(std / np.maximum(mean, _EPS) > epsilon)


@lru_cache(maxsize=1)
def _cellpose_model():
    try:
        from cellpose import models
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("the cellpose segmenter needs `pip install phaseqc[cellpose]`") from exc
    return models.Cellpose(gpu=False, model_type="cyto3")


def cellpose_labels(img: np.ndarray) -> np.ndarray:
    """Cellpose cyto3 instance labels (0 = background, 1..N = cells), automatic cell size."""
    masks, *_ = _cellpose_model().eval(img, channels=[0, 0], diameter=None)
    return np.asarray(masks, dtype=np.int32)


def cellpose(img: np.ndarray) -> np.ndarray:
    return cellpose_labels(img) > 0


#: Local-contrast settings (sigma px, epsilon) calibrated on LIVECell validation
#: (``phaseqc calibrate``), separately for raw input and for each clean-up, so
#: each input is measured with the setting that suits it. Frozen before testing.
CALIBRATED_LOCAL_CONTRAST: dict[str, tuple[float, float]] = {
    # phaseqc calibrate, 2026-11-30: validation error 7.73 pp (raw) and 7.66 pp
    # (restore), vs ~13.4-13.8 pp with the literature epsilon of 0.06.
    "none": (1.4, 0.03),
    "restore": (1.4, 0.03),
}


def local_contrast_calibrated(img: np.ndarray, method: str = "restore") -> np.ndarray:
    """Local contrast with the threshold calibrated for this kind of input (``method`` = clean-up used)."""
    sigma, epsilon = CALIBRATED_LOCAL_CONTRAST.get(method, CALIBRATED_LOCAL_CONTRAST["none"])
    return local_contrast(img, sigma=sigma, epsilon=epsilon)


SEGMENTERS: dict[str, Callable[..., np.ndarray]] = {
    "threshold": threshold,
    "local_contrast": local_contrast,
    "local_contrast_calibrated": local_contrast_calibrated,
    "cellpose": cellpose,
}
#: Segmenters whose settings depend on which clean-up produced the input.
METHOD_AWARE = frozenset({"local_contrast_calibrated"})
FAST_SEGMENTERS = ("threshold", "local_contrast")
