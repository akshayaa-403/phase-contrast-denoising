"""Figures: the beat trace, and a side-by-side video of motion arrows next to the trace."""

from __future__ import annotations

import cv2
import numpy as np


def plot_trace(tr, beats, title="", ax=None, truth=None):
    """Displacement trace with detected beats (red lines) and each beat's span (shaded)."""
    import matplotlib.pyplot as plt

    fps = tr["fps"]
    t = np.arange(len(tr["trace"])) / fps
    ax = ax or plt.subplots(figsize=(11, 3))[1]
    ax.plot(t, tr["trace"], lw=1.2, label="measured displacement")
    if truth is not None:
        tt = truth["d_true"] * tr["scale"]
        ax.plot(np.arange(len(tt)) / fps, tt, lw=1, ls="--", label="true displacement")
    for b in beats:
        ax.axvline(b["peak_s"], color="tab:red", alpha=0.25, lw=1)
        ax.axvspan(b["onset_s"], b["end_s"], color="tab:orange" if b["complete"] else "grey", alpha=0.08)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("displacement (px)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    return ax


def arrow_video(path, tr, flow, grid=16, gain=4.0, out_fps=30, max_seconds=10):
    """Side-by-side mp4: frames with motion arrows | the beat trace with a moving cursor.
    Needs the optional ``video`` extra (imageio + imageio-ffmpeg)."""
    import imageio.v2 as imageio

    small, d, fps, refs = tr["small"], tr["trace"], tr["fps"], tr["refs"]
    T, H, W = small.shape
    step = max(1, int(round(fps / out_fps)))
    idx = np.arange(0, min(T, int(max_seconds * fps)), step)
    PW = max(W, 320)
    lo, hi = float(np.min(d)), float(np.max(d)) + 1e-9
    xs = (np.arange(T) / max(T - 1, 1) * (PW - 20) + 10).astype(int)
    ys = (H - 10 - (d - lo) / (hi - lo) * (H - 20)).astype(int)
    pts = np.stack([xs, ys], 1).reshape(-1, 1, 2)
    gy, gx = np.mgrid[grid // 2 : H : grid, grid // 2 : W : grid]
    writer = imageio.get_writer(str(path), fps=out_fps, codec="libx264", quality=7, macro_block_size=1)
    for i in idx:
        fl = flow(small[refs[i]], small[i : i + 1])[0]
        fl = fl - np.median(fl, axis=(0, 1))
        img = cv2.cvtColor((small[i] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for y, x in zip(gy.ravel(), gx.ravel(), strict=True):
            dx, dy = fl[y, x]
            if dx * dx + dy * dy > 0.04:
                cv2.arrowedLine(img, (int(x), int(y)), (int(x + gain * dx), int(y + gain * dy)), (0, 220, 255), 1, tipLength=0.3)
        panel = np.full((H, PW, 3), 255, np.uint8)
        cv2.polylines(panel, [pts], False, (180, 90, 30), 1)
        cv2.line(panel, (int(xs[i]), 0), (int(xs[i]), H - 1), (40, 40, 220), 1)
        cv2.putText(panel, f"t = {i / fps:5.2f} s", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        frame = np.hstack([img, panel])
        frame = np.pad(frame, ((0, frame.shape[0] % 2), (0, frame.shape[1] % 2), (0, 0)), mode="edge")  # H.264: even sizes
        writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    writer.close()
    return path
