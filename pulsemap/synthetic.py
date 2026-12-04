"""Synthetic beating-tissue videos with known truth, and scoring the pipeline against them.

A textured "tissue" contracts toward a few centres at beat times we choose, so the true beat
times, rate, amplitude and contraction duration are known exactly. Rhythms: ``regular``,
``jitter`` (variable intervals), ``skipped`` (dropped beats) and ``extra`` (premature beats).
Noise, stage drift and frame rate are adjustable.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import ANALYSIS
from .motion import analyze, detect_beats, summarize


def beat_profile(t, cd, tp_frac=0.3):
    """Contraction waveform of one beat: smooth rise to 1 at tp, smooth fall to 0 at cd."""
    tp = tp_frac * cd
    y = np.zeros_like(t)
    rise = (t >= 0) & (t < tp)
    fall = (t >= tp) & (t < cd)
    y[rise] = np.sin(np.pi / 2 * t[rise] / tp) ** 2
    y[fall] = np.cos(np.pi / 2 * (t[fall] - tp) / (cd - tp)) ** 2
    return y


def beat_schedule(rng, rhythm, period, duration, first=0.3):
    """Beat start times for a rhythm type."""
    times, t = [], first
    while t < duration - 0.2:
        times.append(t)
        jit = 0.25 if rhythm == "jitter" else 0.02
        t += max(0.45 * period, period * (1 + rng.normal(0, jit)))
    times = np.array(times)
    if rhythm == "skipped" and len(times) > 4:
        drop = rng.choice(np.arange(1, len(times) - 1), size=max(1, len(times) // 6), replace=False)
        times = np.delete(times, drop)
    if rhythm == "extra" and len(times) > 3:
        add = rng.choice(np.arange(len(times) - 1), size=max(1, len(times) // 6), replace=False)
        times = np.sort(np.r_[times, times[add] + 0.45 * period])
    return times


def synth_video(
    seed=0,
    H=192,
    W=192,
    fps=40,
    duration=8.0,
    rhythm="regular",
    period=1.0,
    cd=0.45,
    amp_px=3.0,
    noise=0.02,
    drift_px_s=0.0,
    n_centres=4,
):
    """Returns (frames float32 [0,1] of shape (T,H,W), truth dict)."""
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.normal(size=(H, W)).astype(np.float32), (0, 0), 1.5)
    tex += 0.7 * cv2.GaussianBlur(rng.normal(size=(H, W)).astype(np.float32), (0, 0), 6)
    tex = (tex - tex.min()) / (tex.max() - tex.min()) * 0.6 + 0.2
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    U = np.zeros((H, W, 2), np.float32)
    r = 0.25 * min(H, W)
    for _ in range(n_centres):
        cy, cx = rng.uniform(0.2, 0.8) * H, rng.uniform(0.2, 0.8) * W
        dx, dy = xx - cx, yy - cy
        g = np.exp(-(dx**2 + dy**2) / (2 * r**2))
        U[..., 0] += -dx / r * g
        U[..., 1] += -dy / r * g
    U *= amp_px / np.sqrt((U**2).sum(-1)).max()
    mean_mag = float(np.sqrt((U**2).sum(-1)).mean())
    times = beat_schedule(rng, rhythm, period, duration)
    T = int(duration * fps)
    t = np.arange(T) / fps
    a = np.zeros(T, np.float32)
    for tb in times:
        a = np.maximum(a, beat_profile(t - tb, cd))
    frames = np.empty((T, H, W), np.float32)
    for i in range(T):
        mx = (xx - a[i] * U[..., 0] - drift_px_s * t[i]).astype(np.float32)  # remap needs float32 maps
        my = (yy - a[i] * U[..., 1]).astype(np.float32)
        f = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        frames[i] = f + rng.normal(0, noise, f.shape).astype(np.float32)
    truth = {
        "beat_peak_s": times + 0.3 * cd,
        "d_true": a * mean_mag,
        "irregular": rhythm != "regular",
        "rate_bpm": 60.0 / float(np.median(np.diff(times))) if len(times) > 1 else np.nan,
        "rhythm": rhythm,
        "fps": fps,
    }
    return np.clip(frames, 0, 1), truth


def evaluate_synthetic(frames, truth, flow, cfg=ANALYSIS):
    """Score one synthetic video: beat F1, rate/amplitude errors (%), CD/TTP errors (ms), rhythm call."""
    fps = truth["fps"]
    s, beats, tr = analyze(frames, fps, flow=flow, max_side=10_000, cfg=cfg)  # analysed at full size
    true_beats = detect_beats(truth["d_true"], fps, cfg)
    ts = summarize(true_beats, cfg)
    det = np.array([b["peak_s"] for b in beats])
    tru = truth["beat_peak_s"]
    tol = cfg["match_tolerance_s"]
    matched, used = 0, set()
    for tb in tru:
        if len(det):
            j = int(np.argmin(np.abs(det - tb)))
            if abs(det[j] - tb) <= tol and j not in used:
                matched += 1
                used.add(j)
    prec = matched / len(det) if len(det) else 0.0
    rec = matched / len(tru) if len(tru) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    def rel(a, b):
        return abs(a - b) / abs(b) if np.isfinite(a) and np.isfinite(b) and b else np.nan

    def ms(a, b):
        return 1000 * abs(a - b) if np.isfinite(a) else np.nan

    return (
        {
            "beat_f1": f1,
            "beat_precision": prec,
            "beat_recall": rec,
            "rate_error_pct": 100 * rel(s["beat_rate_bpm"], ts["beat_rate_bpm"]),
            "amplitude_error_pct": 100 * rel(s["amplitude"], ts["amplitude"]),
            "cd_error_ms": ms(s["contraction_duration_s"], ts["contraction_duration_s"]),
            "ttp_error_ms": ms(s["time_to_peak_s"], ts["time_to_peak_s"]),
            "irregular_true": truth["irregular"],
            "irregular_called": s["irregular"],
            "ms_per_frame": s["ms_per_frame"],
        },
        s,
        beats,
        tr,
    )
