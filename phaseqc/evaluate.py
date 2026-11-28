"""Raw-vs-cleaned evaluation of fixed segmenters against annotated confluence.

For every image and every segmenter, we segment the raw image and the cleaned
image with identical settings and compare both with the reference mask. The
headline quantity per dataset is the *paired* change in absolute confluence
error (cleaned minus raw): negative means clean-up helped.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from phaseqc import __version__
from phaseqc.cleanup import CleanupParams, clean
from phaseqc.datasets import Sample, load_dataset
from phaseqc.metrics import cluster_bootstrap, confluence, dice
from phaseqc.segment import SEGMENTERS

INPUTS = ("raw", "clean")


def evaluate_sample(sample: Sample, segmenters: Iterable[str], params: CleanupParams) -> list[dict]:
    """Rows of results (one per input x segmenter) for one annotated image."""
    raw = sample.load_image()
    images = {"raw": raw, "clean": clean(raw, params)}
    ref_conf = sample.confluence
    rows = []
    for seg_name in segmenters:
        seg = SEGMENTERS[seg_name]
        for inp in INPUTS:
            pred = seg(images[inp])
            pred_conf = confluence(pred)
            rows.append(
                {
                    "dataset": sample.dataset,
                    "image": sample.name,
                    "group": sample.group,
                    "segmenter": seg_name,
                    "input": inp,
                    "ref_confluence": ref_conf,
                    "pred_confluence": pred_conf,
                    "error_pp": 100.0 * (pred_conf - ref_conf),
                    "dice": dice(pred, sample.mask),
                    "n_cells": sample.n_cells,
                    **{f"meta_{k}": v for k, v in sample.meta.items()},
                }
            )
    return rows


def _run_one(args: tuple[Sample, tuple[str, ...], CleanupParams]) -> list[dict]:
    return evaluate_sample(*args)


def evaluate(
    datasets: Iterable[str],
    segmenters: Iterable[str] = tuple(SEGMENTERS),
    params: CleanupParams | None = None,
    root: str | Path | None = None,
    limit: int | None = None,
    workers: int = 1,
) -> list[dict]:
    """Evaluate every image of every dataset; returns per-image result rows."""
    params = params or CleanupParams()
    segs = tuple(segmenters)
    rows: list[dict] = []
    for ds in datasets:
        jobs = ((s, segs, params) for s in load_dataset(ds, root=root, limit=limit))
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for r in pool.map(_run_one, jobs, chunksize=4):
                    rows.extend(r)
        else:
            for job in jobs:
                rows.extend(_run_one(job))
    return rows


def summarize(rows: list[dict], n_boot: int = 2000) -> list[dict]:
    """Per dataset x segmenter: raw and cleaned error with cluster-bootstrap CIs, and the paired change."""
    out = []
    keys = sorted({(r["dataset"], r["segmenter"]) for r in rows})
    for ds, seg in keys:
        sub = [r for r in rows if r["dataset"] == ds and r["segmenter"] == seg]
        by_input = {i: sorted((r for r in sub if r["input"] == i), key=lambda r: r["image"]) for i in INPUTS}
        groups = [r["group"] for r in by_input["raw"]]
        entry = {
            "dataset": ds,
            "segmenter": seg,
            "n_images": len(by_input["raw"]),
            "n_groups": len(set(groups)),
            "ref_confluence_mean_pct": 100.0 * float(np.mean([r["ref_confluence"] for r in by_input["raw"]])),
        }
        for inp in INPUTS:
            err = [r["error_pp"] for r in by_input[inp]]
            entry[f"{inp}_abs_error_pp"] = cluster_bootstrap(np.abs(err), groups, n_boot=n_boot)
            entry[f"{inp}_bias_pp"] = cluster_bootstrap(err, groups, n_boot=n_boot)
            entry[f"{inp}_dice"] = cluster_bootstrap(
                [r["dice"] for r in by_input[inp]], groups, n_boot=n_boot
            )
        delta = [
            abs(c["error_pp"]) - abs(r["error_pp"])
            for r, c in zip(by_input["raw"], by_input["clean"], strict=True)
        ]
        entry["delta_abs_error_pp"] = cluster_bootstrap(delta, groups, n_boot=n_boot)
        delta_dice = [c["dice"] - r["dice"] for r, c in zip(by_input["raw"], by_input["clean"], strict=True)]
        entry["delta_dice"] = cluster_bootstrap(delta_dice, groups, n_boot=n_boot)
        out.append(entry)
    return out


def _fmt(ci: tuple[float, float, float], digits: int = 1) -> str:
    est, lo, hi = ci
    if math.isnan(lo):
        return f"{est:.{digits}f}"
    return f"{est:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def summary_markdown(summary: list[dict]) -> str:
    """A readable results table (95% cluster-bootstrap CIs in brackets)."""
    lines = [
        "| Dataset | Segmenter | Images (groups) | Ref. confluence | |Error| raw (pp) | |Error| cleaned (pp) "
        "| Change (pp) | Bias raw | Bias cleaned | Dice raw | Dice cleaned |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in summary:
        lines.append(
            f"| {e['dataset']} | {e['segmenter']} | {e['n_images']} ({e['n_groups']}) "
            f"| {e['ref_confluence_mean_pct']:.1f}% | {_fmt(e['raw_abs_error_pp'])} | {_fmt(e['clean_abs_error_pp'])} "
            f"| **{_fmt(e['delta_abs_error_pp'])}** | {_fmt(e['raw_bias_pp'])} | {_fmt(e['clean_bias_pp'])} "
            f"| {_fmt(e['raw_dice'], 3)} | {_fmt(e['clean_dice'], 3)} |"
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
