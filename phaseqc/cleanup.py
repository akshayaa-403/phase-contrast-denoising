"""Phase-contrast artifact clean-up that keeps the image looking like phase contrast.

Why the output must still look like a phase-contrast image: the point of this
module is to be a drop-in step *in front of* existing tools (a global threshold,
PHANTAST-style local contrast, Cellpose). Those tools were built for ordinary
phase-contrast images, so the clean-up keeps the same polarity (cells darker
than a mid-grey background), the same background level and the same intensity
range, and only removes what the optics added:

1. **Uneven illumination.** The lamp and condenser rarely light the field
   evenly, so the background drifts slowly across the image. We estimate that
   drift with a very wide blur (much wider than any cell) and divide it out, the
   standard "flat-field" correction.
2. **Halo.** The phase ring in a Zernike objective cannot separate light the
   cell scattered at small angles from unscattered light, so the image loses
   its lowest spatial frequencies. One visible result is a bright rim around
   each cell, a few micrometres wide. We find structure that is *brighter* than
   its surroundings at the halo's scale (a positive Difference-of-Gaussians
   response) and subtract it, pulling the rim back to the background level.

Shade-off (the interiors of large flat cells fading to background) is the same
lost-low-frequency effect; it is not corrected yet, and the evaluation reports
how much error it leaves.

All widths are in pixels. A phase-contrast halo is typically 1-3 micrometres
wide, so the right pixel values depend on the objective and camera; the defaults
were chosen on the LIVECell validation split only (about 1.24 micrometres per
pixel) and are left unchanged for every other dataset.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

_EPS = 1e-6


@dataclass(frozen=True)
class CleanupParams:
    """Settings for :func:`clean`. Widths in pixels; ``0`` disables a step."""

    illumination_sigma: float = 60.0
    """Blur width that estimates the illumination; far larger than a cell."""
    halo_sigma_inner: float = 1.0
    """Fine scale: keeps sharp detail out of the halo estimate."""
    halo_sigma_outer: float = 6.0
    """Coarse scale: the local background the halo stands out from (must exceed the inner one)."""
    halo_strength: float = 1.0
    """How much of the bright halo response to subtract (0 = none, 1 = all of it)."""

    def as_dict(self) -> dict:
        return asdict(self)


def flatten_illumination(img: np.ndarray, sigma: float) -> np.ndarray:
    """Divide out slow illumination drift, keeping the image's median brightness.

    ``background = blur(img, sigma)``; ``out = img / background * median(background)``.
    Division (not subtraction) because illumination scales the light reaching
    the camera: a dimmer corner makes cells and background dimmer by the same
    factor.
    """
    if sigma <= 0:
        return img.astype(np.float32, copy=True)
    background = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    out = img / np.maximum(background, _EPS) * float(np.median(background))
    return out.astype(np.float32)


def halo_response(img: np.ndarray, sigma_inner: float, sigma_outer: float) -> np.ndarray:
    """How much brighter each pixel is than its surroundings at halo scale (>= 0).

    A Difference-of-Gaussians band-pass, ``blur(inner) - blur(outer)``, keeping
    only the positive part: in positive phase contrast the halo is the
    structure that is brighter than the local background.
    """
    if sigma_outer <= sigma_inner:
        raise ValueError(f"halo_sigma_outer ({sigma_outer}) must exceed halo_sigma_inner ({sigma_inner})")
    fine = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma_inner, borderType=cv2.BORDER_REFLECT)
    coarse = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma_outer, borderType=cv2.BORDER_REFLECT)
    return np.maximum(fine - coarse, 0.0).astype(np.float32)


def suppress_halo(img: np.ndarray, sigma_inner: float, sigma_outer: float, strength: float) -> np.ndarray:
    """Subtract ``strength`` times the bright halo response."""
    if strength <= 0:
        return img.astype(np.float32, copy=True)
    return (img - strength * halo_response(img, sigma_inner, sigma_outer)).astype(np.float32)


def clean(img: np.ndarray, params: CleanupParams | None = None, return_stages: bool = False):
    """Run the full clean-up on a grey [0, 1] image; returns float32 clipped to [0, 1].

    With ``return_stages=True`` returns a dict of every intermediate image
    (``input``, ``flat``, ``halo``, ``out``) for inspection.
    """
    p = params or CleanupParams()
    x = np.asarray(img, dtype=np.float32)
    flat = flatten_illumination(x, p.illumination_sigma)
    dehalo = suppress_halo(flat, p.halo_sigma_inner, p.halo_sigma_outer, p.halo_strength)
    out = np.clip(dehalo, 0.0, 1.0)
    if return_stages:
        return {"input": x, "flat": flat, "halo": flat - dehalo, "out": out}
    return out
