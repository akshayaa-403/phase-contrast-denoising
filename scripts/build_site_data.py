"""Build site/data.js (and the demo sprite images) from the committed results.

    python scripts/build_site_data.py [--results results] [--site site]

Everything shown on the page comes from here:
  * results/*.csv and results/prereg/*  - the Colab run (drug study, synthetic sweep, brightfield check)
  * two synthetic demo clips            - generated and measured right now with the package, so the
                                          page shows the tool's real frames, arrows and traces
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cardiomotion import ANALYSIS, config_hash, make_flow
from cardiomotion.stats import experiment_of, per_pair_table
from cardiomotion.synthetic import evaluate_synthetic, synth_video

ROOT = Path(__file__).resolve().parents[1]
PAIR_METRICS = [
    "beat_rate_bpm",
    "amplitude",
    "peak_contraction_velocity",
    "contraction_duration_s",
    "time_to_peak_s",
    "relaxation_time_s",
    "peak_relaxation_velocity",
    "ibi_cv",
]
DRUGS = ["isoproterenol", "mavacamten", "endothelin-1"]


def clean(x):
    """JSON-safe: NaN/inf -> None, numpy -> python, floats rounded."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return None if not math.isfinite(x) else round(x, 5)
    return x


def drug_section(results: Path) -> dict:
    movies = pd.read_csv(results / "drug_movies.csv")
    per_pair = per_pair_table(movies)
    out = {}
    for drug in DRUGS:
        exps = per_pair[per_pair.condition == drug].experiment.unique()
        sub = per_pair[per_pair.experiment.isin(exps)]
        pairs = []
        for pair, g in sub.groupby("pair"):
            g = g.set_index("condition")
            if "baseline" not in g.index or drug not in g.index:
                continue
            pairs.append(
                {
                    "pair": pair.split("#", 1)[1].replace(".0", ""),
                    "baseline": {m: g.loc["baseline", m] for m in PAIR_METRICS},
                    "drug": {m: g.loc[drug, m] for m in PAIR_METRICS},
                }
            )
        n_movies = int(movies.archive.map(experiment_of).isin(exps).sum())
        out[drug] = {"experiment": ", ".join(exps), "movies": n_movies, "pairs": sorted(pairs, key=lambda p: float(p["pair"]))}
    ok = movies[movies.error.isna()] if "error" in movies else movies
    out["_counts"] = {
        "movies": int(len(ok)),
        "movies_failed": int(len(movies) - len(ok)),
        "by_condition": ok.condition.value_counts().to_dict(),
    }
    return out


def synthetic_section(results: Path) -> dict:
    sweep = pd.read_csv(results / "synthetic_sweep.csv")
    keep = [
        "method",
        "noise",
        "drift_px_s",
        "fps",
        "rhythm",
        "beat_f1",
        "rate_error_pct",
        "amplitude_error_pct",
        "cd_error_ms",
        "ttp_error_ms",
        "irregular_true",
        "irregular_called",
        "ms_per_frame",
    ]
    overall = pd.read_csv(results / "synthetic_overall.csv")
    return {"rows": sweep[keep].to_dict("records"), "overall": overall.to_dict("records")}


def demo_clip(name: str, kw: dict, site: Path, grid: int = 12) -> dict:
    """Generate one synthetic clip, measure it with the frozen pipeline, save a JPEG sprite sheet
    of its frames, and return the measured + true traces, beats and per-frame flow arrows."""
    frames, truth = synth_video(**kw)
    flow = make_flow("farneback")
    ev, s, beats, tr = evaluate_synthetic(frames, truth, flow)
    T, H, W = frames.shape
    cols = 16
    rows = math.ceil(T / cols)
    sheet = np.zeros((rows * H, cols * W), np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, cols)
        sheet[r * H : (r + 1) * H, c * W : (c + 1) * W] = (f * 255).astype(np.uint8)
    sprite = f"demo_{name}.jpg"
    cv2.imwrite(str(site / sprite), sheet, [cv2.IMWRITE_JPEG_QUALITY, 82])
    # arrows: the same flow the trace used (frame vs its resting reference, global shift removed)
    ys = np.linspace(H / (2 * grid), H - H / (2 * grid), grid).astype(int)
    xs = np.linspace(W / (2 * grid), W - W / (2 * grid), grid).astype(int)
    small, refs = tr["small"], tr["refs"]
    arrows = []
    for i in range(T):
        fl = flow(small[refs[i]], small[i : i + 1])[0]
        fl = fl - np.median(fl, axis=(0, 1))
        arrows.append([[round(float(fl[y, x, 0]), 2), round(float(fl[y, x, 1]), 2)] for y in ys for x in xs])
    return {
        "name": name,
        "sprite": sprite,
        "frames": T,
        "cols": cols,
        "width": W,
        "height": H,
        "fps": truth["fps"],
        "grid": {"xs": xs.tolist(), "ys": ys.tolist()},
        "arrows": arrows,
        "measured": [round(float(v), 4) for v in tr["trace"]],
        "truth": [round(float(v), 4) for v in truth["d_true"] * tr["scale"]],
        "true_peaks_s": [round(float(t), 3) for t in truth["beat_peak_s"]],
        "beats": [
            {k: b[k] for k in ["peak_s", "onset_s", "end_s", "amplitude", "contraction_duration_s", "complete"]} for b in beats
        ],
        "summary": {k: s[k] for k in ["n_beats", "beat_rate_bpm", "ibi_cv", "irregular", "amplitude", "contraction_duration_s"]},
        "truth_summary": {"rate_bpm": truth["rate_bpm"], "irregular": truth["irregular"], "rhythm": truth["rhythm"]},
        "score": {k: ev[k] for k in ["beat_f1", "rate_error_pct", "amplitude_error_pct", "cd_error_ms"]},
        "settings": kw,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--site", default=str(ROOT / "site"))
    a = ap.parse_args()
    results, site = Path(a.results), Path(a.site)
    prereg = json.load(open(results / "prereg" / "preregistration.json", encoding="utf-8"))
    assert prereg["analysis_config_sha256"] == config_hash(ANALYSIS), "package settings differ from the freeze"
    day1 = json.load(open(results / "day1_check.json", encoding="utf-8"))
    data = {
        "prereg": {
            "frozen_utc": prereg["created_utc"],
            "sha256": prereg["analysis_config_sha256"],
            "version": prereg["analysis_config"]["version"],
            "expectations": prereg["expectations"],
            "statistics": prereg["statistics"],
            "movies": {k: len(v) for k, v in prereg["movies"].items()},
            "settings": prereg["analysis_config"],
        },
        "day1": day1,
        "effects": pd.read_csv(results / "drug_effects.csv").to_dict("records"),
        "drugs": drug_section(results),
        "synthetic": synthetic_section(results),
        "finsberg": pd.read_csv(results / "finsberg_summary.csv").to_dict("records"),
        "demos": [
            demo_clip(
                "regular", {"seed": 21, "H": 128, "W": 128, "fps": 20, "duration": 8.0, "rhythm": "regular", "noise": 0.02}, site
            ),
            demo_clip(
                "extra",
                {"seed": 1, "H": 128, "W": 128, "fps": 20, "duration": 8.0, "rhythm": "extra", "noise": 0.03, "drift_px_s": 1.0},
                site,
            ),
        ],
    }
    (site / "figures").mkdir(exist_ok=True)
    shutil.copy(results / "figures" / "finsberg_traces.png", site / "figures" / "finsberg_traces.png")
    (site / "data.js").write_text(
        "// generated by scripts/build_site_data.py - do not edit\nwindow.CARDIOMOTION = "
        + json.dumps(clean(data), separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )
    print("wrote", site / "data.js", f"{(site / 'data.js').stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
