"""Accuracy measures and honest confidence intervals.

Confluence error is reported in **percentage points** (pp): if the reference is
40% covered and a method says 45%, the error is +5 pp. The signed mean is the
*bias* (does the method systematically over- or under-estimate?); the mean of
absolute values is the typical size of the error.

Confidence intervals use a *cluster bootstrap*: we resample whole groups
(for LIVECell, all frames of one well position) rather than single images,
because consecutive frames of the same well are not independent evidence.
Treating them as independent would make the intervals far too narrow.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def confluence(mask: np.ndarray) -> float:
    """Fraction of the image covered by cells (0-1)."""
    return float(np.asarray(mask, bool).mean())


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    """Dice overlap of two binary masks (1 = identical). Two empty masks score 1."""
    p, r = np.asarray(pred, bool), np.asarray(ref, bool)
    total = p.sum() + r.sum()
    return 1.0 if total == 0 else float(2.0 * np.logical_and(p, r).sum() / total)


def cluster_bootstrap(
    values: Sequence[float],
    groups: Sequence[str],
    stat: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI of ``stat``, resampling whole groups.

    Returns ``(estimate, low, high)``. With a single group the interval is
    undefined and returned as ``(estimate, nan, nan)``.
    """
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(groups)
    estimate = float(stat(v))
    uniq = np.unique(g)
    if len(uniq) < 2:
        return estimate, float("nan"), float("nan")
    members = [np.flatnonzero(g == u) for u in uniq]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        stats[b] = stat(v[np.concatenate([members[i] for i in pick])])
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(stats, [alpha, 1.0 - alpha])
    return estimate, float(lo), float(hi)
