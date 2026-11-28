"""The count, growth-curve and usability experiments (confluence lives in ``evaluate``).

Each function writes its per-image rows and a summary into an output folder,
mirroring ``phaseqc eval``. Raw and cleaned inputs are always compared on the
same images with the same downstream tool.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from phaseqc import __version__
from phaseqc.cleanup import CleanupParams, clean
from phaseqc.counts import CountSample, doubling_time, load_count_benchmark, load_l929
from phaseqc.datasets import load_dataset
from phaseqc.metrics import cluster_bootstrap
from phaseqc.scale import to_working_scale
from phaseqc.segment import cellpose_labels
from phaseqc.usability import DEFECTS, UsabilityThresholds, calibrate, check, scores


def _write(out: Path, name: str, rows: list[dict], summary: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        fields = sorted({k for r in rows for k in r})
        with open(out / f"{name}_per_image.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    summary = {"phaseqc_version": __version__, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **summary}
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _init_worker() -> None:
    try:
        import torch

        torch.set_num_threads(max(1, int(os.environ.get("PHASEQC_TORCH_THREADS", "2"))))
    except ImportError:
        pass


# ---------------------------------------------------------------- counts


def _count_one(args: tuple[CountSample, CleanupParams]) -> dict:
    s, params = args
    raw = to_working_scale(s.load_image(), float(s.meta["pixel_size_um"]))
    out = {"dataset": s.dataset, "image": s.name, "group": s.group, "ref_count": s.count, **s.meta}
    for label, img in (("raw", raw), ("clean", clean(raw, params))):
        out[f"{label}_count"] = int(cellpose_labels(img).max())
    return out


def run_counts(
    sources: list[str], params: CleanupParams, out_dir: str | Path, root=None, workers: int = 6
) -> dict:
    """Cellpose counts on raw vs cleaned images against independent reference counts."""
    loaders = {
        "A172": lambda: load_count_benchmark("A172", root),
        "A549": lambda: load_count_benchmark("A549", root),
        "L929": lambda: load_l929("test", root),
    }
    rows: list[dict] = []
    for src in sources:
        jobs = [(s, params) for s in loaders[src]()]
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            rows.extend(pool.map(_count_one, jobs, chunksize=2))
    summary: dict = {"cleanup_params": params.as_dict(), "datasets": {}}
    for ds in sorted({r["dataset"] for r in rows}):
        sub = [r for r in rows if r["dataset"] == ds]
        groups = [r["group"] for r in sub]
        entry = {
            "n_images": len(sub),
            "n_groups": len(set(groups)),
            "ref_count_mean": float(np.mean([r["ref_count"] for r in sub])),
        }
        for label in ("raw", "clean"):
            err = [r[f"{label}_count"] - r["ref_count"] for r in sub]
            pct = [100 * e / r["ref_count"] for e, r in zip(err, sub, strict=True) if r["ref_count"] > 0]
            pct_groups = [r["group"] for r in sub if r["ref_count"] > 0]
            entry[label] = {
                "mae": cluster_bootstrap(np.abs(err), groups),
                "bias": cluster_bootstrap(err, groups),
                "mape_pct": cluster_bootstrap(np.abs(pct), pct_groups),
                "bias_pct": cluster_bootstrap(pct, pct_groups),
            }
        delta = [abs(r["clean_count"] - r["ref_count"]) - abs(r["raw_count"] - r["ref_count"]) for r in sub]
        entry["delta_mae"] = cluster_bootstrap(delta, groups)
        if ds.startswith("counts-A"):
            entry["growth"] = growth_summary(sub)
        summary["datasets"][ds] = entry
    _write(Path(out_dir), "counts", rows, summary)
    return summary


def growth_summary(rows: list[dict]) -> dict:
    """Per-well doubling time from reference vs. predicted counts, and the error."""
    wells = defaultdict(list)
    for r in rows:
        wells[r["group"]].append(r)
    per_well = []
    for g, rs in sorted(wells.items()):
        rs.sort(key=lambda r: r["time_h"])
        t = [r["time_h"] for r in rs]
        ref = doubling_time(t, [r["ref_count"] for r in rs])
        entry = {
            "well": g,
            "seeding_density": rs[0]["seeding_density"],
            "n_timepoints": len(rs),
            "ref_doubling_h": ref,
        }
        for label in ("raw", "clean"):
            pred = doubling_time(t, [r[f"{label}_count"] for r in rs])
            entry[f"{label}_doubling_h"] = pred
            entry[f"{label}_doubling_error_pct"] = (
                100 * (pred - ref) / ref if math.isfinite(pred) and math.isfinite(ref) else float("nan")
            )
        per_well.append(entry)
    summary = {"per_well": per_well}
    for label in ("raw", "clean"):
        e = [
            w[f"{label}_doubling_error_pct"]
            for w in per_well
            if math.isfinite(w[f"{label}_doubling_error_pct"])
        ]
        summary[f"{label}_median_abs_doubling_error_pct"] = float(np.median(np.abs(e))) if e else float("nan")
        summary[f"{label}_n_wells_fitted"] = len(e)
    return summary


# ---------------------------------------------------------------- usability


def run_usability(
    out_dir: str | Path, root=None, calib_limit: int | None = None, test_per_type: int = 3
) -> dict:
    """Calibrate thresholds on LIVECell validation, then test on LIVECell test with synthetic defects.

    Test images: ``test_per_type`` frames per cell type and position (spread over time).
    Reports, per defect type and severity, the fraction of images flagged, and the
    false-flag rate on the untouched test images.
    """
    calib = [
        scores(to_working_scale(s.load_image(), s.meta["pixel_size_um"]))
        for s in load_dataset("livecell-val", root, calib_limit)
    ]
    thresholds = calibrate(calib)
    test = list(load_dataset("livecell-test", root))
    by_group = defaultdict(list)
    for s in test:
        by_group[s.group].append(s)
    picked = []
    for g in sorted(by_group):
        ss = sorted(by_group[g], key=lambda s: (s.meta["time_h"], s.meta["crop"]))
        idx = np.linspace(0, len(ss) - 1, test_per_type).round().astype(int)
        picked.extend(ss[i] for i in sorted(set(idx)))
    rows = []
    for s in picked:
        img = to_working_scale(s.load_image(), s.meta["pixel_size_um"])
        base = check(img, thresholds)
        rows.append(
            {
                "image": s.name,
                "defect": "none",
                "severity": 0,
                "flagged": not base["usable"],
                "problems": ";".join(base["problems"]),
            }
        )
        for name, (fn, levels) in DEFECTS.items():
            for lv in levels:
                r = check(fn(img, lv), thresholds)
                rows.append(
                    {
                        "image": s.name,
                        "defect": name,
                        "severity": lv,
                        "flagged": not r["usable"],
                        "problems": ";".join(r["problems"]),
                    }
                )
    table = defaultdict(list)
    for r in rows:
        table[(r["defect"], r["severity"])].append(r["flagged"])
    summary = {
        "thresholds": thresholds.as_dict(),
        "n_calibration_images": len(calib),
        "n_test_images": len(picked),
        "flag_rate": [
            {"defect": d, "severity": sv, "flagged_pct": 100 * float(np.mean(v)), "n": len(v)}
            for (d, sv), v in sorted(table.items(), key=lambda kv: (kv[0][0] != "none", kv[0]))
        ],
    }
    _write(Path(out_dir), "usability", rows, summary)
    return summary


def default_thresholds_from(summary_path: str | Path) -> UsabilityThresholds:
    return UsabilityThresholds(**json.loads(Path(summary_path).read_text())["thresholds"])
