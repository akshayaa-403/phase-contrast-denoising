"""Reading microscope images into one consistent format.

Every function downstream expects a 2-D ``float32`` array scaled to [0, 1].
Phase contrast is a monochrome technique, so colour files (some cameras save
three identical channels) are averaged to one grey channel.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tifffile

IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def to_gray01(arr: np.ndarray) -> np.ndarray:
    """Convert an image array of any common dtype/layout to grey float32 in [0, 1].

    Integer images are divided by their dtype's maximum (255 for 8-bit, 65535
    for 16-bit), which keeps absolute brightness comparable between frames of
    the same experiment. Float images already in [0, 1] are kept; other float
    images are min-max scaled.
    """
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        gray = a[..., :3].astype(np.float32).mean(axis=-1)
    elif a.ndim == 2:
        gray = a.astype(np.float32)
    else:
        raise ValueError(f"expected a 2-D grey or HxWx3/4 colour image, got shape {a.shape}")

    if np.issubdtype(a.dtype, np.integer):
        gray /= float(np.iinfo(a.dtype).max)
    elif gray.size and (gray.min() < 0.0 or gray.max() > 1.0):
        lo, hi = float(gray.min()), float(gray.max())
        gray = (gray - lo) / (hi - lo) if hi > lo else np.zeros_like(gray)
    return np.ascontiguousarray(gray, dtype=np.float32)


def read_image(path: str | Path) -> np.ndarray:
    """Read one image file as grey float32 in [0, 1] (see :func:`to_gray01`)."""
    p = Path(path)
    if p.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"unsupported image type {p.suffix!r} for {p}")
    # OpenCV decodes the compressed TIFFs these datasets use (LZW) without extra
    # packages; tifffile is the fallback for TIFF variants OpenCV rejects.
    arr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if arr is None and p.suffix.lower() in {".tif", ".tiff"}:
        arr = tifffile.imread(p)
    if arr is None:
        raise OSError(f"could not read image: {p}")
    return to_gray01(arr)
