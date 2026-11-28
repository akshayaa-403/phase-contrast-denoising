"""Cell counts and growth curves, checked against independent references.

Why counts need an independent reference: the LIVECell *nuclear count
benchmark* (Edlund et al. 2021) imaged A172 and A549 cells whose nuclei carry a
fluorescent label, and counted the fluorescent nuclei. Those counts come from a
different imaging channel than the phase-contrast image we analyse, so they are
a fair answer key for a label-free count.

Growth curves: a culture in exponential growth doubles its cell number every
*doubling time* ``Td``. On a log scale the count rises in a straight line with
slope ``ln 2 / Td``. Once cells fill the surface they stop dividing (contact
inhibition) and the curve flattens, so ``Td`` is fitted only on the early part
of each well's series, where the reference count is below 60% of its maximum.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from phaseqc.datasets import data_root
from phaseqc.io import read_image

_BENCH_NAME = re.compile(r"(?P<well>[A-Z]\d+)-(?P<pos>\d+)_(?P<date>\d{6})_(?P<time>\d{4})\.png$")
COUNT_PIXEL_SIZE_UM = {"A172": 1.243, "A549": 1.243, "L929": 0.5}  # L929: assumed, see docs/DATA.md


@dataclass
class CountSample:
    dataset: str
    name: str
    group: str
    image_path: Path
    count: float
    meta: dict

    def load_image(self) -> np.ndarray:
        return read_image(self.image_path)


def load_count_benchmark(cell_line: str, root=None) -> Iterator[CountSample]:
    """LIVECell nuclear-count benchmark images with fluorescent-nuclei counts.

    Images whose reference count is missing (NaN in the published file) are skipped.
    """
    base = data_root(root)
    counts = json.loads((base / f"{cell_line}_counts.json").read_text(encoding="utf-8"))
    rows = []
    for dirpath, _, files in os.walk(base / cell_line):
        for f in files:
            m = _BENCH_NAME.match(f)
            if not m:
                continue
            value = counts.get(f)
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if math.isnan(value):
                continue
            t = datetime.strptime(m["date"] + m["time"], "%y%m%d%H%M")
            density = Path(dirpath).name
            rows.append((t, f, Path(dirpath) / f, value, m["well"], density))
    if not rows:
        raise FileNotFoundError(f"no count-benchmark images found for {cell_line} under {base}")
    t0 = min(r[0] for r in rows)
    for t, f, path, value, well, density in sorted(rows, key=lambda r: (r[4], r[0])):
        yield CountSample(
            dataset=f"counts-{cell_line}",
            name=f,
            group=f"{cell_line}:{well}",
            image_path=path,
            count=value,
            meta={
                "well": well,
                "seeding_density": density,
                "time_h": (t - t0).total_seconds() / 3600,
                "pixel_size_um": COUNT_PIXEL_SIZE_UM[cell_line],
            },
        )


def load_l929(split: str = "test", root=None) -> Iterator[CountSample]:
    """L929-PhC images with the number of manually boxed cells as the count (all classes)."""
    base = data_root(root) / "L929-PhC_Dataset" / split
    for img in sorted((base / "images").iterdir()):
        if img.suffix.lower() not in {".jpg", ".png", ".tif"}:
            continue
        label = base / "labels" / (img.stem + ".txt")
        n = sum(1 for line in label.read_text().splitlines() if line.strip()) if label.exists() else 0
        series = img.stem.split("-", 1)[-1].rsplit("_", 1)[0]  # e.g. 1085_P2_20x_Ph
        yield CountSample(
            dataset=f"counts-L929-{split}",
            name=img.name,
            group=f"L929:{series}",
            image_path=img,
            count=float(n),
            meta={"pixel_size_um": COUNT_PIXEL_SIZE_UM["L929"]},
        )


def doubling_time(times_h, counts, max_fraction: float = 0.6) -> float:
    """Doubling time (h) from a log-linear fit over the exponential phase.

    Uses points whose count is below ``max_fraction`` of the series maximum
    (at least three points); returns NaN if growth cannot be estimated.
    """
    t = np.asarray(times_h, float)
    c = np.asarray(counts, float)
    ok = np.isfinite(c) & (c > 0)
    t, c = t[ok], c[ok]
    if len(c) < 3:
        return float("nan")
    early = c <= max_fraction * c.max()
    if early.sum() < 3:
        early = np.argsort(t)[:3]
    slope = np.polyfit(t[early], np.log(c[early]), 1)[0]
    return float(math.log(2) / slope) if slope > 1e-6 else float("nan")


def logistic(t, n0: float, k: float, r: float):
    """Logistic growth: starts at n0, grows at rate r, levels off at carrying capacity k."""
    t = np.asarray(t, float)
    return k / (1.0 + (k / n0 - 1.0) * np.exp(-r * t))


def fit_logistic(times_h, values) -> dict | None:
    """Fit a logistic curve; returns {n0, k, r} or None if the fit fails."""
    from scipy.optimize import curve_fit

    t = np.asarray(times_h, float)
    y = np.asarray(values, float)
    ok = np.isfinite(y) & (y > 0)
    t, y = t[ok], y[ok]
    if len(y) < 4:
        return None
    p0 = (max(y[0], 1e-3), max(y.max() * 1.1, 1e-3), 0.05)
    try:
        (n0, k, r), _ = curve_fit(
            logistic, t, y, p0=p0, bounds=([1e-6, 1e-6, 1e-4], [np.inf, np.inf, 5.0]), maxfev=20000
        )
    except (RuntimeError, ValueError):
        return None
    return {"n0": float(n0), "k": float(k), "r": float(r)}


def time_to_reach(fit: dict, target: float) -> float:
    """Hours (from t=0 of the fit) until the logistic curve reaches ``target``; inf if it never does."""
    n0, k, r = fit["n0"], fit["k"], fit["r"]
    if target >= k:
        return float("inf")
    if target <= n0:
        return 0.0
    return float(math.log((k / n0 - 1.0) / (k / target - 1.0)) / r)
