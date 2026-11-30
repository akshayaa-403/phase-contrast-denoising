"""Phase-contrast artifact clean-up that keeps the image looking like phase contrast.

Background, for readers who are not microscopists
-------------------------------------------------
Cells are almost transparent. Light passing through a cell is not dimmed much;
it is *delayed* (a phase shift proportional to the cell's thickness times its
refractive-index difference from the medium). Zernike phase contrast turns
that delay into brightness by shifting and dimming the unscattered background
light with a ring inside the objective. The ring has a finite width, so light
the cell scatters only slightly (its large, smooth features) also passes
through the ring and is treated like background. In effect the microscope
applies a **high-pass filter** to the cell:

* the image loses the cell's large-scale content, so the interior of a big
  flat cell fades towards the background grey (**shade-off**), and
* the missing low frequencies appear as a bright rim around each cell
  (**halo**), because a high-pass filter overshoots at edges.

On top of the optics, the field is rarely lit evenly (**uneven illumination**).

The methods
-----------
All three keep the output in the same "language" as a phase-contrast image
(cells darker than a mid-grey background, same background level), so it can be
handed to tools built for phase contrast, and all are measured against each
other in the evaluation:

``flatfield``
    Illumination correction only: divide by a very wide blur of the image.
``dehalo``
    Flat-field, then subtract the part of the image that is *brighter* than its
    surroundings at halo scale (a positive Difference-of-Gaussians band).
    Removes the rim; does nothing about shade-off.
``restore`` (default)
    Flat-field, then undo the high-pass filter itself, following the linear
    imaging model of Yin, Kanade et al. (Med. Image Anal. 2012). The observed
    darkening ``d = background - image`` is modelled as ``d = f - K * f``,
    where ``f`` is the cell's optical thickness and ``K`` is a blur at the
    scale of the halo (the light that leaks through the ring). A plain inverse
    cannot work: the optics remove the lowest frequencies almost completely.
    What makes recovery possible are two facts about cells: thickness is never
    negative, and it varies smoothly. We find ``f >= 0`` minimising
    ``|d - (f - K*f)|^2 + smoothness * |grad f|^2`` by projected gradient
    steps, preconditioned in Fourier space so ~20 steps suffice. The output is
    ``image - K*f``: exactly the brightness the optics added (the halo and the
    faded interiors) is taken away again, while every fine detail of the
    original image stays.
    Structures that the model cannot explain with non-negative thickness
    (very bright, rounded dividing cells) are left untouched. On images
    generated from this model, the recovered thickness correlates 0.99 with
    the truth (``tests/test_core.py``).

Settings are physical lengths in micrometres, applied on the working scale
(:mod:`phaseqc.scale`). Defaults were chosen on the LIVECell validation split
only and are frozen for every test set.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy import fft as sp_fft

from phaseqc.scale import um_to_px

_EPS = 1e-6
METHODS = ("none", "flatfield", "dehalo", "restore")


@dataclass(frozen=True)
class CleanupParams:
    """Settings for :func:`clean`. Lengths in micrometres."""

    method: str = "restore"
    illumination_um: float = 80.0
    """Width of the blur that estimates illumination; far larger than any cell."""
    halo_um: float = 6.0
    """Scale of the halo / ring-leakage blur (dehalo: outer DoG width; restore: K's sigma)."""
    strength: float = 1.0
    """dehalo: fraction of the bright band removed."""
    smoothness: float = 0.01
    """restore: weight of the smoothness prior (larger = smoother, more cautious thickness map)."""
    iterations: int = 20
    """restore: number of projected-gradient steps."""
    ridge: float = 1e-3
    """restore: penalty on thickness itself. Caps how much thickness the solver may
    invent from the faintest, least-constrained frequencies (an image that is dark
    but has no halo would otherwise be "explained" by an enormously thick object)."""

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")

    def as_dict(self) -> dict:
        return asdict(self)


def background_level(img: np.ndarray) -> float:
    """The grey level of empty substrate: the most common level of a lightly smoothed image.

    The median is wrong once cells cover more than half the field; the
    histogram peak stays on the background because the substrate is the most
    uniform thing in the image.
    """
    smooth = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigmaX=2.0)
    lo, hi = np.percentile(smooth, [0.5, 99.5])
    if hi - lo < _EPS:
        return float(np.median(smooth))
    hist, edges = np.histogram(smooth, bins=128, range=(lo, hi))
    hist = np.convolve(hist, np.ones(5) / 5, mode="same")
    i = int(np.argmax(hist))
    return float((edges[i] + edges[i + 1]) / 2)


def flatten_illumination(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Divide out slow illumination drift, keeping the median brightness."""
    if sigma_px <= 0:
        return img.astype(np.float32, copy=True)
    background = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma_px, borderType=cv2.BORDER_REFLECT)
    return (img / np.maximum(background, _EPS) * float(np.median(background))).astype(np.float32)


def suppress_halo(img: np.ndarray, sigma_px: float, strength: float) -> np.ndarray:
    """Subtract ``strength`` x the positive DoG band (fine 1 px vs. ``sigma_px``)."""
    fine = cv2.GaussianBlur(img, (0, 0), sigmaX=1.0, borderType=cv2.BORDER_REFLECT)
    coarse = cv2.GaussianBlur(img, (0, 0), sigmaX=max(sigma_px, 1.5), borderType=cv2.BORDER_REFLECT)
    return (img - strength * np.maximum(fine - coarse, 0.0)).astype(np.float32)


def restore_thickness(
    img: np.ndarray,
    sigma_px: float,
    smoothness: float,
    iterations: int = 20,
    ridge: float = 0.0,
    delta: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Non-negative, smooth inverse of the phase-contrast high-pass.

    Returns ``(f, Kf)``: the optical-thickness map (>= 0, background 0) and its
    blur ``K*f``, which is what the optics subtracted from the image.

    Each step is ``f <- max(0, f - P (A f - H d))`` with ``H = 1 - K``,
    ``A = H^2 + smoothness * |2 pi k|^2 + ridge`` and preconditioner
    ``P = 1 / (A + delta)``,
    all applied in Fourier space. The average thickness is removed completely by
    the optics, so nothing in the data constrains it and the non-negativity steps
    let it drift; it is pinned afterwards by setting ``K*f`` to zero on empty
    substrate (its histogram peak). ``ridge`` optionally penalises thickness
    directly.
    """
    d = (background_level(img) - img).astype(np.float32)
    pad = int(np.ceil(4 * sigma_px)) + 16
    shape = (
        sp_fft.next_fast_len(d.shape[0] + 2 * pad, real=True),
        sp_fft.next_fast_len(d.shape[1] + 2 * pad, real=True),
    )
    extra = (shape[0] - d.shape[0] - 2 * pad, shape[1] - d.shape[1] - 2 * pad)
    dp = np.pad(d, ((pad, pad + extra[0]), (pad, pad + extra[1])), mode="reflect")
    ky = np.fft.fftfreq(shape[0]).astype(np.float32)[:, None]
    kx = np.fft.rfftfreq(shape[1]).astype(np.float32)[None, :]
    k2 = kx**2 + ky**2
    k_hat = np.exp(-2.0 * (np.pi * sigma_px) ** 2 * k2)  # Gaussian blur K in frequency space
    h = 1.0 - k_hat
    a = h * h + smoothness * 4.0 * np.pi**2 * k2
    a = a + ridge
    precond = 1.0 / (a + delta)
    step_a = (precond * a).astype(np.float32)
    h_d = (sp_fft.rfft2(dp) * (precond * h)).astype(np.complex64)
    f = np.zeros_like(dp)
    for _ in range(iterations):
        f = np.maximum(f - sp_fft.irfft2(step_a * sp_fft.rfft2(f) - h_d, s=shape), 0.0)
    kf = sp_fft.irfft2(sp_fft.rfft2(f) * k_hat, s=shape)
    crop = (slice(pad, pad + d.shape[0]), slice(pad, pad + d.shape[1]))
    f, kf = f[crop].astype(np.float32), kf[crop].astype(np.float32)
    # Empty substrate has zero thickness, so whatever constant K*f carries there is
    # drift from the projection steps, not signal; remove it.
    offset = background_level(kf)
    return np.maximum(f - offset, 0.0), kf - offset


def clean(img: np.ndarray, params: CleanupParams | None = None, return_stages: bool = False):
    """Run the selected clean-up on a working-scale grey [0, 1] image.

    Returns float32 in [0, 1]; with ``return_stages=True`` a dict of
    intermediates (``input``, ``flat``, ``out`` and, for restore, ``thickness``).
    """
    p = params or CleanupParams()
    x = np.asarray(img, dtype=np.float32)
    stages: dict[str, np.ndarray] = {"input": x}
    if p.method == "none":
        out = x.copy()
    else:
        flat = flatten_illumination(x, um_to_px(p.illumination_um))
        stages["flat"] = flat
        if p.method == "flatfield":
            out = flat
        elif p.method == "dehalo":
            out = suppress_halo(flat, um_to_px(p.halo_um), p.strength)
        else:
            thickness, subtracted = restore_thickness(
                flat, um_to_px(p.halo_um), p.smoothness, p.iterations, ridge=p.ridge
            )
            stages["thickness"] = thickness
            # The image is background - (f - K*f); adding K*f back leaves background - f
            # with all of the original fine detail intact.
            out = flat - subtracted
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    stages["out"] = out
    return stages if return_stages else out
