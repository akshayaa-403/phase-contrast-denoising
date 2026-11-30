"""Raw-vs-cleaned evaluation of fixed segmenters against annotated confluence.

For every image, every clean-up method and every segmenter, we segment the
image with identical segmenter settings and compare with the reference mask.
``none`` is the raw image. The headline quantity per dataset is the *paired*
change in absolute confluence error versus raw (negative = clean-up helped),
with a cluster-bootstrap confidence interval.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from phaseqc import __version__
from phaseqc.cleanup import CleanupParams, clean
from phaseqc.datasets import Sample, load_dataset
from phaseqc.metrics import cluster_bootstrap, confluence, dice
from phaseqc.scale import mask_to_working_scale, to_working_scale
from phaseqc.segment import METHOD_AWARE, SEGMENTERS

RAW = "none"


def evaluate_sample(
    sample: Sample, segmenters: Sequence[str], methods: Sequence[str], params: CleanupParams
) -> list[dict]:
    """Result rows (one per method x segmenter) for one annotated image."""
    px = float(sample.meta["pixel_size_um"])
    raw = to_working_scale(sample.load_image(), px)
    ref = mask_to_working_scale(sample.mask, px)
    ref_conf = confluence(ref)
    rows = []
    for method in methods:
        img = raw if method == RAW else clean(raw, dataclasses.replace(params, method=method))
        for seg_name in segmenters:
            seg = SEGMENTERS[seg_name]
            pred = seg(img, method=method) if seg_name in METHOD_AWARE else seg(img)
            pred_conf = confluence(pred)
            rows.append(
                {
                    "dataset": sample.dataset,
                    "image": sample.name,
                    "group": sample.group,
                    "segmenter": seg_name,
                    "method": method,
                    "ref_confluence": ref_conf,
                    "pred_confluence": pred_conf,
                    "error_pp": 100.0 * (pred_conf - ref_conf),
                    "dice": dice(pred, ref),
                    "n_cells": sample.n_cells,
                    **{f"meta_{k}": v for k, v in sample.meta.items()},
                }
            )
    return rows


def _limit_threads() -> None:
    """Keep parallel workers from each grabbing every CPU core for PyTorch."""
    try:
        import torch

        torch.set_num_threads(max(1, int(os.environ.get("PHASEQC_TORCH_THREADS", "2"))))
    except ImportError:
        pass


def _run_one(args) -> list[dict]:
    return evaluate_sample(*args)


def evaluate(
    datasets: Iterable[str],
    segmenters: Sequence[str] = ("threshold", "local_contrast"),
    methods: Sequence[str] = (RAW, "restore"),
    params: CleanupParams | None = None,
    root: str | Path | None = None,
    limit: int | None = None,
    names: set[str] | None = None,
    workers: int = 1,
    crop: int | None = None,
) -> list[dict]:
    """Evaluate every image of every dataset; returns per-image result rows.

    ``crop`` keeps only that LIVECell crop (1-4) of each frame: a quarter of the
    images, still covering every cell type, well, position and time point.
    """
    params = params or CleanupParams()
    methods = tuple(dict.fromkeys([RAW, *methods]))  # raw always first, no duplicates
    rows: list[dict] = []
    for ds in datasets:
        samples = load_dataset(ds, root, limit, names)
        if crop is not None:
            samples = (s for s in samples if s.meta.get("crop", crop) == crop)
        jobs = [(s, tuple(segmenters), methods, params) for s in samples]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_limit_threads) as pool:
                for r in pool.map(_run_one, jobs, chunksize=2):
                    rows.extend(r)
        else:
            for job in jobs:
                rows.extend(_run_one(job))
    return rows


def summarize(rows: list[dict], n_boot: int = 2000) -> list[dict]:
    """Per dataset x segmenter x method: error, bias, Dice and the paired change vs raw, with CIs."""
    out = []
    for ds, seg in sorted({(r["dataset"], r["segmenter"]) for r in rows}):
        sub = [r for r in rows if r["dataset"] == ds and r["segmenter"] == seg]
        methods = list(dict.fromkeys(r["method"] for r in sub))
        by_m = {m: sorted((r for r in sub if r["method"] == m), key=lambda r: r["image"]) for m in methods}
        raw = by_m[RAW]
        groups = [r["group"] for r in raw]
        for m in methods:
            cur = by_m[m]
            err = [r["error_pp"] for r in cur]
            entry = {
                "dataset": ds,
                "segmenter": seg,
                "method": m,
                "n_images": len(cur),
                "n_groups": len(set(groups)),
                "ref_confluence_mean_pct": 100.0 * float(np.mean([r["ref_confluence"] for r in cur])),
                "abs_error_pp": cluster_bootstrap(np.abs(err), groups, n_boot=n_boot),
                "bias_pp": cluster_bootstrap(err, groups, n_boot=n_boot),
                "dice": cluster_bootstrap([r["dice"] for r in cur], groups, n_boot=n_boot),
            }
            if m != RAW:
                d_err = [abs(c["error_pp"]) - abs(r["error_pp"]) for r, c in zip(raw, cur, strict=True)]
                d_dice = [c["dice"] - r["dice"] for r, c in zip(raw, cur, strict=True)]
                entry["delta_abs_error_pp"] = cluster_bootstrap(d_err, groups, n_boot=n_boot)
                entry["delta_dice"] = cluster_bootstrap(d_dice, groups, n_boot=n_boot)
            out.append(entry)
    return out


def fmt_ci(ci: Sequence[float] | None, digits: int = 1) -> str:
    if ci is None:
        return "-"
    est, lo, hi = ci
    if math.isnan(lo):
        return f"{est:.{digits}f}"
    return f"{est:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def summary_markdown(summary: list[dict]) -> str:
    """Readable results table (95% cluster-bootstrap CIs in brackets)."""
    lines = [
        "| Dataset | Segmenter | Clean-up | Images (groups) | Ref. confluence | Abs. error (pp) "
        "| Change vs raw (pp) | Bias (pp) | Dice | Change in Dice |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in summary:
        lines.append(
            f"| {e['dataset']} | {e['segmenter']} | {e['method']} | {e['n_images']} ({e['n_groups']}) "
            f"| {e['ref_confluence_mean_pct']:.1f}% | {fmt_ci(e['abs_error_pp'])} "
            f"| {fmt_ci(e.get('delta_abs_error_pp'))} | {fmt_ci(e['bias_pp'])} "
            f"| {fmt_ci(e['dice'], 3)} | {fmt_ci(e.get('delta_dice'), 3)} |"
        )
    return "\n".join(lines)


def write_results(
    rows: list[dict], summary: list[dict], out_dir: str | Path, params: CleanupParams, argv: list[str]
) -> Path:
    """Write per-image CSV, summary JSON (with settings and version) and a Markdown table."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k.startswith("meta_"), k))
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    record = {
        "phaseqc_version": __version__,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "command": argv,
        "cleanup_params": params.as_dict(),
        "summary": summary,
    }
    (out / "summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(summary_markdown(summary) + "\n", encoding="utf-8")
    return out
