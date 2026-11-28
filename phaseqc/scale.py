"""Putting every image on one physical scale before any processing.

Microscopes differ in how many micrometres one pixel covers (objective
magnification x camera pixel size x adapter). A filter that is "6 pixels wide"
spans 7.5 um on a LIVECell image but only 2.6 um on a 10x Glioma C6 image, so
pixel-based settings silently change meaning between microscopes. We therefore
resample every image to one *working scale* (LIVECell's native 1.243 um/px)
and define all settings there. Confluence is a fraction of area, so resampling
does not change it.
"""

from __future__ import annotations

import cv2
import numpy as np

WORKING_UM_PER_PX = 1.243


def scale_factor(pixel_size_um: float) -> float:
    """Linear resize factor from a native pixel size to the working scale."""
    if pixel_size_um <= 0:
        raise ValueError(f"pixel size must be positive, got {pixel_size_um}")
    return pixel_size_um / WORKING_UM_PER_PX


def _target_shape(shape: tuple[int, int], factor: float) -> tuple[int, int]:
    h, w = shape
    return max(1, round(h * factor)), max(1, round(w * factor))


def to_working_scale(img: np.ndarray, pixel_size_um: float) -> np.ndarray:
    """Resample an image to the working scale (area-averaging when shrinking)."""
    f = scale_factor(pixel_size_um)
    if abs(f - 1.0) < 1e-3:
        return img
    h, w = _target_shape(img.shape[:2], f)
    interp = cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def mask_to_working_scale(mask: np.ndarray, pixel_size_um: float) -> np.ndarray:
    """Resample a binary mask; a working pixel is foreground if at least half of it was."""
    f = scale_factor(pixel_size_um)
    if abs(f - 1.0) < 1e-3:
        return mask.astype(bool)
    h, w = _target_shape(mask.shape[:2], f)
    interp = cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR
    return cv2.resize(mask.astype(np.float32), (w, h), interpolation=interp) >= 0.5


def um_to_px(um: float) -> float:
    """Convert a physical length to working-scale pixels."""
    return um / WORKING_UM_PER_PX
