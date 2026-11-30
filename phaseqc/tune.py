"""Choosing clean-up settings on the tuning split only (LIVECell validation).

A grid search over the restoration's two settings (halo scale and
regularisation). The objective is the mean absolute confluence error averaged
over the fast segmenters, so the settings are not tailored to one tool. The
chosen values are then frozen as the package defaults before any test set is
evaluated; the grid and its scores are saved so the choice can be audited.
"""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np

from phaseqc.cleanup import CleanupParams
from phaseqc.evaluate import RAW, evaluate
from phaseqc.segment import FAST_SEGMENTERS

HALO_UM_GRID = (3.0, 6.0, 10.0)
SMOOTHNESS_GRID = (0.01, 0.1)
RIDGE_GRID = (1e-4, 1e-3, 1e-2)


def score(rows: list[dict], method: str) -> float:
    """Mean |error| (pp) over images, averaged over segmenters."""
    per_seg = []
    for seg in sorted({r["segmenter"] for r in rows}):
        errs = [abs(r["error_pp"]) for r in rows if r["segmenter"] == seg and r["method"] == method]
        per_seg.append(float(np.mean(errs)))
    return float(np.mean(per_seg))


def tune(
    dataset: str = "livecell-val", root=None, workers: int = 8, out_dir: str | Path = "results/tuning"
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = []
    raw_score = None
    for halo_um, smooth, ridge in itertools.product(HALO_UM_GRID, SMOOTHNESS_GRID, RIDGE_GRID):
        params = CleanupParams(method="restore", halo_um=halo_um, smoothness=smooth, ridge=ridge)
        rows = evaluate([dataset], FAST_SEGMENTERS, ("restore",), params, root=root, workers=workers)
        if raw_score is None:
            raw_score = score(rows, RAW)
        s = score(rows, "restore")
        table.append({"halo_um": halo_um, "smoothness": smooth, "ridge": ridge, "mean_abs_error_pp": s})
        print(
            f"halo_um={halo_um:5.1f} smooth={smooth:5.2f} ridge={ridge:7.4f}  |error|={s:.3f} pp  (raw {raw_score:.3f})",
            flush=True,
        )
    best = min(table, key=lambda r: r["mean_abs_error_pp"])
    with open(out / "grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    result = {"dataset": dataset, "raw_mean_abs_error_pp": raw_score, "best": best, "grid": table}
    (out / "best.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# ---------------------------------------------------------------- segmenter calibration

LC_SIGMA_GRID = (1.4, 2.5, 4.0)
LC_EPSILON_GRID = (0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.06)
CAL_INPUTS = ("none", "restore")


def _calibration_rows(sample) -> list[dict]:
    import cv2

    from phaseqc.cleanup import clean
    from phaseqc.metrics import confluence
    from phaseqc.scale import mask_to_working_scale, to_working_scale
    from phaseqc.segment import _tidy

    px = float(sample.meta["pixel_size_um"])
    raw = to_working_scale(sample.load_image(), px)
    ref = confluence(mask_to_working_scale(sample.mask, px))
    rows = []
    for inp in CAL_INPUTS:
        img = raw if inp == "none" else clean(raw, CleanupParams())
        for sigma in LC_SIGMA_GRID:
            mean = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
            mean_sq = cv2.GaussianBlur(img * img, (0, 0), sigmaX=sigma)
            contrast = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0)) / np.maximum(mean, 1e-6)
            for eps in LC_EPSILON_GRID:
                pred = confluence(_tidy(contrast > eps))
                rows.append(
                    {"input": inp, "sigma": sigma, "epsilon": eps, "abs_error_pp": 100 * abs(pred - ref)}
                )
    return rows


def calibrate_local_contrast(
    dataset: str = "livecell-val", root=None, workers: int = 8, out_dir="results/calibration"
) -> dict:
    """Choose local-contrast (sigma, epsilon) on the tuning split, separately for raw and restored input.

    Separate choices keep the comparison fair: each input gets the setting that
    suits it best, so a difference on the test sets is not an artefact of a
    threshold that happens to favour one of them.
    """
    from concurrent.futures import ProcessPoolExecutor

    from phaseqc.datasets import load_dataset

    samples = list(load_dataset(dataset, root))
    table: dict[tuple, list[float]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rows in pool.map(_calibration_rows, samples, chunksize=4):
            for r in rows:
                table.setdefault((r["input"], r["sigma"], r["epsilon"]), []).append(r["abs_error_pp"])
    grid = [
        {"input": k[0], "sigma": k[1], "epsilon": k[2], "mean_abs_error_pp": float(np.mean(v))}
        for k, v in sorted(table.items())
    ]
    best = {
        inp: min((g for g in grid if g["input"] == inp), key=lambda g: g["mean_abs_error_pp"])
        for inp in CAL_INPUTS
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {"dataset": dataset, "n_images": len(samples), "best": best, "grid": grid}
    (out / "best.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
