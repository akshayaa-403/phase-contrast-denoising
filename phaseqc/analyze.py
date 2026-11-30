"""Analyse a folder of your own phase-contrast images.

For each image: usability checks, clean-up, confluence and (optionally) a
Cellpose cell count. For a time series: a logistic growth curve fitted to
confluence and the forecast time to reach a target confluence (e.g. when to
passage). Everything runs locally; nothing is uploaded.

Usability: with 5 or more images, each image is compared with the rest of
the folder (batch rule); pass ``thresholds`` (e.g. from ``phaseqc
usability-calibrate`` on your own good images) to use fixed limits instead.

Time stamps come from ``--interval-h`` (frames taken every N hours, in file
name order) or, by default, from the files' modification times.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

from phaseqc import __version__
from phaseqc.cleanup import CleanupParams, clean
from phaseqc.counts import fit_logistic, logistic, time_to_reach
from phaseqc.io import IMAGE_SUFFIXES, read_image
from phaseqc.metrics import confluence
from phaseqc.scale import to_working_scale
from phaseqc.segment import METHOD_AWARE, SEGMENTERS, cellpose_labels
from phaseqc.usability import MIN_BATCH, UsabilityThresholds, check_batch, scores, threshold_problems


def _segment(name: str, img, method: str):
    seg = SEGMENTERS[name]
    return seg(img, method=method) if name in METHOD_AWARE else seg(img)


def list_images(folder: str | Path) -> list[Path]:
    files = [p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()]
    return sorted(files, key=lambda p: p.name)


def analyze_folder(
    folder: str | Path,
    pixel_size_um: float,
    segmenter: str = "local_contrast_calibrated",
    params: CleanupParams | None = None,
    count: bool = False,
    interval_h: float | None = None,
    target_confluence_pct: float = 80.0,
    thresholds: UsabilityThresholds | None = None,
) -> dict:
    params = params or CleanupParams()
    files = list_images(folder)
    if not files:
        raise FileNotFoundError(f"no images ({', '.join(sorted(IMAGE_SUFFIXES))}) in {folder}")
    if interval_h is not None:
        times = [i * interval_h for i in range(len(files))]
    else:
        mt = [p.stat().st_mtime for p in files]
        times = [(m - min(mt)) / 3600 for m in mt]
    imgs = [to_working_scale(read_image(p), pixel_size_um) for p in files]
    score_rows = [scores(img) for img in imgs]
    if thresholds is not None:
        mode = "fixed thresholds (yours)"
        problems = [threshold_problems(s, thresholds) for s in score_rows]
    elif len(imgs) >= MIN_BATCH:
        mode = "batch comparison"
        problems = check_batch(score_rows)
    else:
        mode = "fixed thresholds (LIVECell defaults; may not suit your microscope)"
        problems = [threshold_problems(s, UsabilityThresholds()) for s in score_rows]
    rows = []
    for path, t, img, sc, probs in zip(files, times, imgs, score_rows, problems, strict=True):
        cleaned = clean(img, params)
        row = {
            "file": path.name,
            "time_h": round(t, 3),
            "usable": not probs,
            "problems": "; ".join(probs),
            "confluence_pct": round(100 * confluence(_segment(segmenter, cleaned, params.method)), 2),
            "raw_confluence_pct": round(100 * confluence(_segment(segmenter, img, "none")), 2),
            **{k: round(v, 5) for k, v in sc.items()},
        }
        if count:
            row["cell_count"] = int(cellpose_labels(cleaned).max())
        rows.append(row)

    usable = [r for r in rows if r["usable"]]
    growth = None
    if len(usable) >= 4 and len({r["time_h"] for r in usable}) >= 4:
        fit = fit_logistic([r["time_h"] for r in usable], [r["confluence_pct"] for r in usable])
        if fit:
            t_target = time_to_reach(fit, target_confluence_pct)
            last = max(r["time_h"] for r in usable)
            growth = {
                "model": "logistic, fitted to confluence % of usable frames",
                **fit,
                "target_confluence_pct": target_confluence_pct,
                "hours_from_start_to_target": t_target,
                "hours_after_last_frame_to_target": (t_target - last) if math.isfinite(t_target) else None,
                "curve": [
                    {
                        "time_h": round(tt, 2),
                        "confluence_pct": round(float(logistic(tt, fit["n0"], fit["k"], fit["r"])), 2),
                    }
                    for tt in [last * i / 50 for i in range(0, 76)]
                ],
            }
    return {
        "phaseqc_version": __version__,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "folder": str(Path(folder).resolve()),
        "pixel_size_um": pixel_size_um,
        "segmenter": segmenter,
        "cleanup": asdict(params),
        "usability_mode": mode,
        "n_images": len(rows),
        "n_usable": len(usable),
        "images": rows,
        "growth": growth,
    }


def write_analysis(result: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = result["images"]
    with open(out / "images.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "analysis.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return out
