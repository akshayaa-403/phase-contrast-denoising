"""Statistics: paired drug effects with bootstrap confidence intervals, and method agreement.

The unit of analysis is an independent biological sample (one engineered tissue), not a movie.
In SarcGraph-2DMB each experiment has its own baseline movies and its ``pair_id`` restarts at 1,
so a sample is identified by experiment + pair id and each drug is compared only with its own
experiment's baseline.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


def bootstrap_ci(values, n=10000, seed=0, stat=np.mean):
    """(estimate, 2.5th percentile, 97.5th percentile) of ``stat`` over ``n`` bootstrap resamples."""
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    boots = stat(v[rng.integers(0, len(v), size=(n, len(v)))], axis=1)
    return (float(stat(v)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def bland_altman(a, b) -> dict:
    """Bias and 95% limits of agreement between two methods measuring the same things."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    diff = a[m] - b[m]
    if len(diff) < 2:
        return {"n": int(len(diff)), "bias": np.nan, "loa_low": np.nan, "loa_high": np.nan}
    bias, sd = diff.mean(), diff.std(ddof=1)
    return {"n": int(len(diff)), "bias": float(bias), "loa_low": float(bias - 1.96 * sd), "loa_high": float(bias + 1.96 * sd)}


def icc_a1(a, b) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single measurement (Shrout & Fleiss)."""
    X = np.c_[np.asarray(a, float), np.asarray(b, float)]
    X = X[np.isfinite(X).all(1)]
    n, k = X.shape
    if n < 3:
        return np.nan
    g, r, c = X.mean(), X.mean(1), X.mean(0)
    msr = k * ((r - g) ** 2).sum() / (n - 1)
    msc = n * ((c - g) ** 2).sum() / (k - 1)
    mse = ((X - r[:, None] - c[None, :] + g) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


# ---------------------------------------------------------------- SarcGraph-2DMB drug study
CONDITION_TAGS = r"\.(baseline(\.GFP)?|300nM\.GFP|10min|Iso\.50nM\.GFP)$"


def experiment_of(archive: str) -> str:
    """``Quartz.2862.D1.Myk.300nM.GFP.m003.7z`` -> ``Quartz.2862.D1.Myk`` (the experiment)."""
    stem = re.sub(r"\.m\d+\.7z$", "", archive)
    return re.sub(CONDITION_TAGS, "", stem)


def per_pair_table(drug_movies: pd.DataFrame) -> pd.DataFrame:
    """One row per (experiment, pair, condition): the mean over that sample's movies."""
    D = drug_movies[drug_movies["error"].isna()].copy() if "error" in drug_movies else drug_movies.copy()
    D["experiment"] = D.archive.map(experiment_of)
    D["pair"] = D.experiment + "#" + D["sample"].astype(str)
    return D.groupby(["experiment", "pair", "condition"]).mean(numeric_only=True).reset_index()


def drug_effect(per_pair: pd.DataFrame, metric: str, drug: str) -> dict:
    """Mean paired log(drug / baseline) with a 95% bootstrap CI, over independent pairs."""
    drg = per_pair[per_pair.condition == drug]
    exps = drg.experiment.unique()
    base = per_pair[(per_pair.condition == "baseline") & per_pair.experiment.isin(exps)].set_index("pair")[metric]
    drg = drg.set_index("pair")[metric]
    paired = base.index.intersection(drg.index)
    b, d = base.loc[paired], drg.loc[paired]
    ok = (b > 0) & (d > 0) & np.isfinite(b) & np.isfinite(d)
    lr = np.log(d[ok] / b[ok])
    if len(lr) < 3:
        return {"design": "insufficient", "n_pairs": int(len(lr)), "log_ratio": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    est, lo, hi = bootstrap_ci(lr.values)
    return {"design": "paired", "n_pairs": int(len(lr)), "log_ratio": est, "ci_low": lo, "ci_high": hi}


def verdict(eff: dict, direction: str | None) -> str:
    """confirmed / contradicted / not detected (or exploratory when nothing was predicted)."""
    if not np.isfinite(eff["ci_low"]):
        return "insufficient data"
    if direction is None:
        return "exploratory"
    up, down = eff["ci_low"] > 0, eff["ci_high"] < 0
    if (direction == "up" and up) or (direction == "down" and down):
        return "confirmed"
    return "contradicted" if (up or down) else "not detected"


def drug_effects(drug_movies: pd.DataFrame, expectations: dict) -> pd.DataFrame:
    """Test every preregistered prediction. ``expectations`` is the ``expectations`` block of
    ``preregistration.json``: {drug: {"primary": [metric, dir] | None, "secondary": [[metric, dir], ...]}}."""
    per_pair = per_pair_table(drug_movies)
    rows = []
    for drug, e in expectations.items():
        tests = ([("primary",) + tuple(e["primary"])] if e["primary"] else []) + [
            ("secondary",) + tuple(x) for x in e["secondary"]
        ]
        if not tests:
            tests = [("exploratory", m, None) for m in ["beat_rate_bpm", "amplitude"]]
        for role, metric, direction in tests:
            eff = drug_effect(per_pair, metric, drug)
            rows.append(
                {
                    "drug": drug,
                    "role": role,
                    "metric": metric,
                    "predicted": direction or "-",
                    **eff,
                    "fold_change": float(np.exp(eff["log_ratio"])) if np.isfinite(eff["log_ratio"]) else np.nan,
                    "verdict": verdict(eff, direction),
                }
            )
    return pd.DataFrame(rows)
