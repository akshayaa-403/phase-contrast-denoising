"""Fixed, unretrained foreground segmenters (cell vs. background).

These are the *downstream tools* whose accuracy the clean-up is meant to
improve. They are deliberately fixed: the same settings run on raw and on
cleaned images, on every dataset, so any difference comes from the input.

* ``threshold``: the simplest possible tool. Pixels whose brightness differs
  strongly from the background (darker cell bodies or brighter halos) count as
  cell; "strongly" is chosen per image by Otsu's method. On raw phase contrast
  this counts the halo as cell, which is exactly the failure clean-up targets.
* ``local_contrast``: the core of PHANTAST (Jaccard et al. 2014), a published
  confluence tool. Cells are textured and background is smooth, so a pixel is
  cell if the local standard deviation divided by the local mean exceeds a
  threshold. PHANTAST's own halo correction is *not* included, so this measures
  what our clean-up adds to the uncorrected method.

Both fill small holes and drop specks smaller than ``min_area`` pixels.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_holes, remove_small_objects

_EPS = 1e-6


def _tidy(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Fill holes and remove specks smaller than ``min_area`` pixels."""
    mask = remove_small_holes(mask, max_size=min_area * 4)
    return remove_small_objects(mask, max_size=min_area)


def threshold(img: np.ndarray, smooth_sigma: float = 2.0, min_area: int = 50) -> np.ndarray:
    """Otsu threshold on the smoothed absolute deviation from the median background."""
    background = float(np.median(img))
    deviation = cv2.GaussianBlur(np.abs(img - background), (0, 0), sigmaX=smooth_sigma)
    if float(deviation.max() - deviation.min()) < _EPS:
        return np.zeros(img.shape, bool)
    return _tidy(deviation > threshold_otsu(deviation), min_area)


def local_contrast(
    img: np.ndarray, sigma: float = 1.4, epsilon: float = 0.06, min_area: int = 50
) -> np.ndarray:
    """PHANTAST-style local contrast: ``std / mean`` in a Gaussian window above ``epsilon``.

    Defaults follow Jaccard et al. 2014 (sigma ~1.4 px, epsilon ~0.06).
    """
    mean = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
    mean_sq = cv2.GaussianBlur(img * img, (0, 0), sigmaX=sigma)
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    contrast = std / np.maximum(mean, _EPS)
    return _tidy(contrast > epsilon, min_area)


SEGMENTERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "threshold": threshold,
    "local_contrast": local_contrast,
}
