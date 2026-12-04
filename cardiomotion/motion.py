"""From a video to beat measurements.

1. **Resting frames.** Heart cells beat, then rest. Frames where the picture changes least
   (judged over a 0.2 s window) are the relaxed state.
2. **Displacement trace.** Each frame is compared, by optical flow, with the most recent resting
   frame before it. The per-frame median flow is subtracted (stage drift moves everything together;
   contraction is local), and the mean remaining displacement is the trace.
3. **Beats.** Peaks of the trace, after removing a slow rolling-minimum baseline, are beats. Their
   timing gives rate and rhythm; their shape gives amplitude, contraction duration, time to peak,
   relaxation time and peak contraction / relaxation velocities.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

from .config import ANALYSIS
from .flow import make_flow
from .video import resize_frames

SHAPE_METRICS = [
    "amplitude",
    "contraction_duration_s",
    "time_to_peak_s",
    "relaxation_time_s",
    "peak_contraction_velocity",
    "peak_relaxation_velocity",
]


def rest_frames(small: np.ndarray, fps: float, cfg: dict = ANALYSIS) -> list[int]:
    """Resting moments: frames where the picture changes least, judged over a window long enough
    that the brief standstill at peak contraction doesn't count. At most one per min_beat_interval."""
    T = len(small)
    diff = np.array([np.abs(small[i + 1] - small[i]).mean() for i in range(T - 1)] + [np.inf])
    diff[-1] = diff[-2] if T > 1 else 0.0
    w = max(1, int(round(cfg["reference_window_s"] * fps)))
    q = uniform_filter1d(diff, w, mode="nearest")
    cand, _ = find_peaks(-q, distance=max(1, int(cfg["min_beat_interval_s"] * fps)))
    cand = [int(c) for c in cand if q[c] <= np.percentile(q, cfg["rest_percentile"])]
    return cand or [int(np.argmin(q))]


def motion_trace(frames, fps, flow, cfg=ANALYSIS, max_side=None, load_scale=1.0) -> dict:
    """Displacement trace (pixels at analysis scale): each frame is compared with the most recent
    resting frame before it, so slow drift can only build up over one beat, never the whole recording."""
    small, scale = resize_frames(frames, max_side or cfg["max_side_px"])
    scale *= load_scale
    T = len(small)
    rests = rest_frames(small, fps, cfg)
    refs = np.searchsorted(rests, np.arange(T), side="right") - 1
    refs = np.asarray(rests)[np.clip(refs, 0, None)]  # frames before the first rest use the first rest
    raw = np.empty(T, np.float32)
    t0 = time.time()
    for r in np.unique(refs):
        idx = np.where(refs == r)[0]
        for i in range(0, len(idx), 32):
            sel = idx[i : i + 32]
            fl = flow(small[r], small[sel])
            if cfg.get("remove_global_shift", True):
                fl = fl - np.median(fl, axis=(1, 2), keepdims=True)  # drift moves everything together
            raw[sel] = np.sqrt((fl**2).sum(-1)).mean(axis=(1, 2))
    seconds = time.time() - t0
    bw = max(3, int(round(cfg["baseline_window_s"] * fps)))
    baseline = uniform_filter1d(minimum_filter1d(raw, bw, mode="nearest"), bw, mode="nearest")
    d = raw - baseline
    sw = max(1, int(round(cfg["smooth_window_s"] * fps)))
    d = uniform_filter1d(d, sw, mode="nearest")
    return {
        "trace": d,
        "raw": raw,
        "baseline": baseline,
        "refs": refs,
        "rest_frames": rests,
        "scale": scale,
        "fps": fps,
        "small": small,
        "flow_seconds": seconds,
        "ms_per_frame": 1000 * seconds / T,
    }


def _cross_before(x, lo, p, thr):
    idx = np.where(x[lo : p + 1] < thr)[0]
    if not len(idx):
        return float(lo)
    i = lo + idx[-1]
    if i >= p:
        return float(p)
    x0, x1 = x[i], x[i + 1]
    return i + (thr - x0) / (x1 - x0) if x1 != x0 else float(i)


def _cross_after(x, p, hi, thr):
    idx = np.where(x[p : hi + 1] <= thr)[0]
    if not len(idx):
        return float(hi)
    i = p + idx[0]
    if i <= p:
        return float(p)
    x0, x1 = x[i - 1], x[i]
    return (i - 1) + (x0 - thr) / (x0 - x1) if x0 != x1 else float(i)


def detect_beats(d, fps, cfg=ANALYSIS) -> list[dict]:
    """One dict per beat (times in seconds, amplitude in trace units, velocities in units/s)."""
    d = np.asarray(d, float)
    rng = np.percentile(d, 99) - np.percentile(d, 1)
    if rng <= 1e-9:
        return []
    peaks, _ = find_peaks(d, prominence=cfg["min_prominence_frac"] * rng, distance=max(1, int(cfg["min_beat_interval_s"] * fps)))
    vel = np.gradient(d) * fps
    beats = []
    for k, p in enumerate(peaks):
        left = peaks[k - 1] if k > 0 else 0
        right = peaks[k + 1] if k + 1 < len(peaks) else len(d) - 1
        lo_l = left + int(np.argmin(d[left : p + 1]))
        lo_r = p + int(np.argmin(d[p : right + 1]))
        h_on, h_off = d[p] - d[lo_l], d[p] - d[lo_r]
        onset = _cross_before(d, lo_l, p, d[lo_l] + cfg["edge_frac"] * h_on)
        end = _cross_after(d, p, lo_r, d[lo_r] + cfg["edge_frac"] * h_off)
        r90 = _cross_after(d, p, lo_r, d[p] - cfg["relax_frac"] * h_off)
        o, e = int(np.floor(onset)), int(np.ceil(end))
        beats.append(
            {
                "peak_s": p / fps,
                "onset_s": onset / fps,
                "end_s": end / fps,
                "amplitude": float(h_on),
                "contraction_duration_s": (end - onset) / fps,
                "time_to_peak_s": (p - onset) / fps,
                "relaxation_time_s": (r90 - p) / fps,
                "peak_contraction_velocity": float(vel[o : p + 1].max()) if p >= o else np.nan,
                "peak_relaxation_velocity": float(-vel[p : e + 1].min()) if e >= p else np.nan,
                # a beat cut off by the start or end of the recording has unreliable shape metrics
                "complete": bool(lo_l > 0 and lo_r < len(d) - 1 and onset > lo_l and end < lo_r),
            }
        )
    return beats


def summarize(beats, cfg=ANALYSIS) -> dict:
    """Per-recording summary: rhythm metrics from all beats, shape metrics (medians) from complete beats."""
    out = {"n_beats": len(beats)}
    peaks = np.array([b["peak_s"] for b in beats])
    ibi = np.diff(peaks)
    if len(ibi):
        med = float(np.median(ibi))
        out.update(
            {
                "beat_rate_bpm": 60.0 / med,
                "ibi_mean_s": float(ibi.mean()),
                "ibi_sd_s": float(ibi.std(ddof=1)) if len(ibi) > 1 else 0.0,
                "ibi_cv": float(ibi.std(ddof=1) / ibi.mean()) if len(ibi) > 1 else 0.0,
                "rmssd_s": float(np.sqrt(np.mean(np.diff(ibi) ** 2))) if len(ibi) > 1 else 0.0,
                "n_irregular_beats": int(np.sum(np.abs(ibi - med) / med > cfg["irregular_ibi_dev"])),
            }
        )
        out["irregular"] = bool(out["ibi_cv"] > cfg["irregular_cv"] or out["n_irregular_beats"] > 0)
    else:
        out.update({k: np.nan for k in ["beat_rate_bpm", "ibi_mean_s", "ibi_sd_s", "ibi_cv", "rmssd_s"]})
        out["n_irregular_beats"], out["irregular"] = 0, False
    complete = [b for b in beats if b["complete"]]
    out["n_complete_beats"] = len(complete)
    for m in SHAPE_METRICS:
        out[m] = float(np.median([b[m] for b in complete])) if complete else np.nan
    return out


def analyze(frames, fps, method="farneback", flow=None, max_side=None, load_scale=1.0, cfg=ANALYSIS):
    """Full pipeline for one recording -> (summary dict, beats, trace dict).

    ``load_scale`` is the shrink factor returned by :func:`cardiomotion.video.load_video`, so
    amplitudes and velocities are reported in original-image pixels.
    """
    flow = flow or make_flow(method, cfg)
    tr = motion_trace(frames, fps, flow, cfg=cfg, max_side=max_side, load_scale=load_scale)
    beats = detect_beats(tr["trace"], fps, cfg)
    s = summarize(beats, cfg)
    s["method"], s["ms_per_frame"], s["analysis_scale"] = flow.name, tr["ms_per_frame"], tr["scale"]
    for m in ["amplitude", "peak_contraction_velocity", "peak_relaxation_velocity"]:
        s[m] = s[m] / tr["scale"] if np.isfinite(s[m]) else np.nan
    return s, beats, tr
