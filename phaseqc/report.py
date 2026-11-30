"""Collect the experiment outputs into one evidence file for the dashboard and a Markdown report.

Numbers are read from the result folders written by ``phaseqc eval``,
``phaseqc counts``, ``phaseqc usability-eval`` and ``phaseqc tune``; the prose
(lede, findings, limitations) comes from ``docs/evidence_text.json`` so that
interpretation is written and reviewed by a person, never generated.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from phaseqc import __version__
from phaseqc.cleanup import CleanupParams

DATASET_LABELS = {
    "livecell-test": "LIVECell test (Incucyte)",
    "glioma-spec-test": "Glioma C6 spec test (BestScope)",
    "glioma-gen": "Glioma C6 gen (BestScope)",
}
SEGMENTER_LABELS = {
    "threshold": "Threshold",
    "local_contrast": "Local contrast (published settings)",
    "local_contrast_calibrated": "Local contrast (calibrated)",
    "cellpose": "Cellpose cyto3",
}
COUNT_LABELS = {
    "counts-A172": "A172 (LIVECell counts)",
    "counts-A549": "A549 (LIVECell counts)",
    "counts-L929-test": "L929 test (other microscope)",
}


def _load(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _clean(x):
    """JSON-safe: NaN/inf -> None, tuples -> lists."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    return x


def build_evidence(results: Path, text_path: Path) -> dict:
    text = _load(text_path) or {}
    conf_rows, ablation = [], []
    for folder in ("confluence_fast", "confluence_calibrated", "confluence_cellpose"):
        s = _load(results / folder / "summary.json")
        if not s:
            continue
        by_key: dict = {}
        for e in s["summary"]:
            by_key.setdefault((e["dataset"], e["segmenter"]), {})[e["method"]] = e
        for (ds, seg), methods in by_key.items():
            raw, rest = methods.get("none"), methods.get("restore")
            if not raw or not rest:
                continue
            conf_rows.append(
                {
                    "dataset": ds,
                    "dataset_label": DATASET_LABELS.get(ds, ds),
                    "segmenter": seg,
                    "segmenter_label": SEGMENTER_LABELS.get(seg, seg),
                    "n_images": raw["n_images"],
                    "n_groups": raw["n_groups"],
                    "ref_confluence_pct": raw["ref_confluence_mean_pct"],
                    "raw_abs_error": raw["abs_error_pp"],
                    "clean_abs_error": rest["abs_error_pp"],
                    "delta_abs_error": rest["delta_abs_error_pp"],
                    "raw_bias": raw["bias_pp"],
                    "clean_bias": rest["bias_pp"],
                    "raw_dice": raw["dice"],
                    "clean_dice": rest["dice"],
                    "subset": "one crop per frame"
                    if folder == "confluence_cellpose" and ds.startswith("livecell")
                    else "all",
                }
            )
            if {"flatfield", "dehalo"} <= set(methods):
                ablation.append(
                    {
                        "dataset_label": DATASET_LABELS.get(ds, ds),
                        "segmenter_label": SEGMENTER_LABELS.get(seg, seg),
                        **{m: methods[m]["delta_abs_error_pp"] for m in ("flatfield", "dehalo", "restore")},
                    }
                )
    order = list(DATASET_LABELS)
    seg_order = list(SEGMENTER_LABELS)
    conf_rows.sort(
        key=lambda r: (
            order.index(r["dataset"]) if r["dataset"] in order else 99,
            seg_order.index(r["segmenter"]),
        )
    )

    counts, growth = [], []
    c = _load(results / "counts" / "counts_summary.json")
    if c:
        for ds, e in c["datasets"].items():
            counts.append(
                {
                    "label": COUNT_LABELS.get(ds, ds),
                    "n_images": e["n_images"],
                    "n_groups": e["n_groups"],
                    "ref_mean": e["ref_count_mean"],
                    "raw_mape": e["raw"]["mape_pct"],
                    "clean_mape": e["clean"]["mape_pct"],
                    "raw_bias_pct": e["raw"]["bias_pct"],
                    "clean_bias_pct": e["clean"]["bias_pct"],
                    "delta_mae": e["delta_mae"],
                }
            )
            g = e.get("growth")
            if g:
                growth.append(
                    {
                        "label": COUNT_LABELS.get(ds, ds),
                        "n_wells": g["clean_n_wells_fitted"],
                        "raw": g["raw_median_abs_doubling_error_pct"],
                        "clean": g["clean_median_abs_doubling_error_pct"],
                    }
                )

    usability = None
    u = _load(results / "usability" / "usability_summary.json")
    if u:
        n = u["n_test_images"]
        usability = {
            "thresholds": u["thresholds"],
            "rows": u["flag_rate"],
            "note": text.get(
                "usability_note",
                f"Fixed thresholds calibrated on {u['n_calibration_images']} LIVECell validation images. "
                f"Tested on {n['livecell']} LIVECell test and {n['glioma']} Glioma C6 images with simulated defects.",
            ),
        }

    tuning = _load(results / "tuning" / "best.json")
    return _clean(
        {
            "generated": time.strftime("%Y-%m-%d"),
            "version": __version__,
            "params": CleanupParams().as_dict(),
            "lede": text.get("lede", ""),
            "findings": text.get("findings", []),
            "limitations": text.get("limitations", []),
            "confluence": conf_rows,
            "ablation": ablation,
            "counts": counts,
            "growth": growth,
            "usability": usability,
            "tuning": {"raw": tuning["raw_mean_abs_error_pp"], "best": tuning["best"], "grid": tuning["grid"]}
            if tuning
            else None,
        }
    )


def _ci(v, d=1) -> str:
    if not v:
        return "-"
    est, lo, hi = v
    return f"{est:.{d}f}" if lo is None else f"{est:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def evidence_markdown(ev: dict) -> str:
    lines = ["# Results", "", ev["lede"], ""]
    for f in ev["findings"]:
        lines += [f"- {f}"]
    lines += ["", "## Confluence error (percentage points; 95% cluster-bootstrap CI)", ""]
    lines += [
        "| Dataset | Segmenter | Images (groups) | Raw | Cleaned | Change | Bias raw | Bias cleaned | Dice raw | Dice cleaned |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in ev["confluence"]:
        lines.append(
            f"| {r['dataset_label']}{' (1 crop/frame)' if r['subset'] != 'all' else ''} | {r['segmenter_label']} | {r['n_images']} ({r['n_groups']}) "
            f"| {_ci(r['raw_abs_error'])} | {_ci(r['clean_abs_error'])} | **{_ci(r['delta_abs_error'])}** | {_ci(r['raw_bias'])} | {_ci(r['clean_bias'])} "
            f"| {_ci(r['raw_dice'], 2)} | {_ci(r['clean_dice'], 2)} |"
        )
    if ev["ablation"]:
        lines += [
            "",
            "## Ablation: change in error vs raw (pp)",
            "",
            "| Dataset | Segmenter | Illumination only | Halo only | Restore |",
            "|---|---|---|---|---|",
        ]
        for r in ev["ablation"]:
            lines.append(
                f"| {r['dataset_label']} | {r['segmenter_label']} | {_ci(r['flatfield'])} | {_ci(r['dehalo'])} | {_ci(r['restore'])} |"
            )
    if ev["counts"]:
        lines += [
            "",
            "## Cell counts (Cellpose cyto3)",
            "",
            "| Dataset | Images (groups) | Mean ref. | Abs % error raw | Abs % error cleaned | Bias % raw | Bias % cleaned |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in ev["counts"]:
            lines.append(
                f"| {r['label']} | {r['n_images']} ({r['n_groups']}) | {r['ref_mean']:.0f} | {_ci(r['raw_mape'])} | {_ci(r['clean_mape'])} | {_ci(r['raw_bias_pct'])} | {_ci(r['clean_bias_pct'])} |"
            )
    if ev["growth"]:
        lines += [
            "",
            "## Doubling time from counts",
            "",
            "| Dataset | Wells | Median abs error raw | Median abs error cleaned |",
            "|---|---|---|---|",
        ]
        for g in ev["growth"]:
            lines.append(f"| {g['label']} | {g['n_wells']} | {g['raw']:.1f}% | {g['clean']:.1f}% |")
    if ev["usability"]:
        lines += [
            "",
            "## Usability checks (simulated defects): % of images flagged",
            "",
            ev["usability"]["note"],
            "",
            "| Defect | Severity | LIVECell, fixed | LIVECell, batch | Glioma, fixed | Glioma, batch |",
            "|---|---|---|---|---|---|",
        ]
        for r in ev["usability"]["rows"]:
            lines.append(
                f"| {r['defect']} | {r['severity']} | {r['livecell_fixed_pct']:.0f}% | {r['livecell_batch_pct']:.0f}% "
                f"| {r['glioma_fixed_pct']:.0f}% | {r['glioma_batch_pct']:.0f}% |"
            )
    if ev["tuning"]:
        b = ev["tuning"]["best"]
        lines += [
            "",
            "## Tuning (LIVECell validation only)",
            "",
            f"Raw mean |error| {ev['tuning']['raw']:.2f} pp; best restore setting {b} .",
        ]
    if ev["limitations"]:
        lines += ["", "## Limitations", ""] + [f"- {x}" for x in ev["limitations"]]
    return "\n".join(lines) + "\n"


def export(
    results: str | Path = "results",
    web_out: str | Path = "web/data/evidence.json",
    text: str | Path = "docs/evidence_text.json",
) -> dict:
    ev = build_evidence(Path(results), Path(text))
    out = Path(web_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ev, indent=1), encoding="utf-8")
    Path("docs").mkdir(exist_ok=True)
    Path("docs/RESULTS.md").write_text(evidence_markdown(ev), encoding="utf-8")
    return ev
