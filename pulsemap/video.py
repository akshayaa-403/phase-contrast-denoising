"""Reading microscope videos frame by frame, without loading a whole recording into memory.

Supported: multi-page TIFF, NumPy ``.npy`` stacks, Nikon ``.nd2`` (needs the ``nd2`` package),
and ordinary ``.avi`` / ``.mp4`` / ``.mov`` files.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .config import ANALYSIS

log = logging.getLogger(__name__)

VIDEO_EXT = {".tif", ".tiff", ".npy", ".avi", ".mp4", ".mov", ".nd2"}
TIME_AXES = "TIQZ"  # tifffile/nd2 axis letters that can mean "time"


def guess_time_axis(a: np.ndarray) -> int:
    """For a 3-D array: the time axis is the one along which neighbouring slices are most alike
    (consecutive frames barely change; neighbouring image rows differ more). Reads only ~80 slices."""
    scores = []
    for ax in range(3):
        n = a.shape[ax]
        if n < 3:
            scores.append(np.inf)
            continue
        idx = np.linspace(0, n - 2, min(n - 1, 40)).astype(int)
        s0 = np.take(a, idx, axis=ax).astype(np.float32)
        s1 = np.take(a, idx + 1, axis=ax).astype(np.float32)
        scores.append(float(np.abs(s1 - s0).mean() / (s0.std() + 1e-6)))
    return int(np.argmin(scores))


def _lazy_frames(arr, axes: str):
    """Given a memory-mapped / lazy array and its axis letters, return (n_frames, get(i)).
    get(i) returns one frame as (Y, X) or (C, Y, X), reading only that frame."""
    axes = axes.upper()
    t_ax = next((axes.index(c) for c in TIME_AXES if c in axes and arr.shape[axes.index(c)] > 1), None)
    if t_ax is None:
        raise ValueError(f"no time axis among {axes} {arr.shape}")

    def get(i):
        sl = [slice(None)] * len(axes)
        sl[t_ax] = i
        rest = "".join(c for k, c in enumerate(axes) if k != t_ax)
        x = np.asarray(arr[tuple(sl)])
        for c in list(rest):  # other axes (e.g. Z, a second T): take the first slice
            if c not in "YXCS":
                x = np.take(x, 0, axis=rest.index(c))
                rest = rest.replace(c, "")
        if "S" in rest:  # RGB samples -> grey
            x = np.moveaxis(x, rest.index("S"), -1)[..., :3].mean(-1)
            rest = rest.replace("S", "")
        if "C" in rest:
            x = np.moveaxis(x, rest.index("C"), 0)
            rest = "C" + rest.replace("C", "")
        return x

    return arr.shape[t_ax], get


def open_video(path, time_axis="auto"):
    """Open a video WITHOUT reading it all: returns (n_frames, get(i), fps or None)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        a = np.load(path, mmap_mode="r")  # allow_pickle stays False: a pickled file can run code
        if a.ndim == 4 and a.shape[-1] in (1, 3, 4):
            axes = "TYXS"
        elif a.ndim == 4:
            axes = "TCYX"
        else:
            ax = guess_time_axis(a) if time_axis == "auto" else int(time_axis)
            axes = ["TYX", "YTX", "YXT"][ax]
        n, get = _lazy_frames(a, axes)
        return n, get, None
    if ext in (".tif", ".tiff"):
        import tifffile

        tf = tifffile.TiffFile(str(path))
        series = tf.series[0]
        axes = series.axes
        log.info("TIFF series: shape %s, axes %s", series.shape, axes)
        try:
            arr = tifffile.memmap(str(path))  # zero-copy for uncompressed files
            if arr.shape != tuple(series.shape):
                arr = arr.reshape(series.shape)
        except Exception:
            arr = None
        if arr is None:  # compressed: read page by page
            pages = tf.pages
            if len(pages) > 1 and pages[0].ndim == 2:
                return len(pages), (lambda i: pages[i].asarray()), None
            arr = series.asarray()  # last resort (small files only)
        if not any(c in axes for c in TIME_AXES) and len(axes) == 3:
            axes = "T" + axes[1:]
        n, get = _lazy_frames(arr, axes)
        return n, get, None
    if ext == ".nd2":
        import nd2

        f = nd2.ND2File(str(path))
        axes = "".join(k[0].upper() for k in f.sizes.keys())
        n, get = _lazy_frames(f.to_dask(), axes)
        return n, get, None
    if ext in (".avi", ".mp4", ".mov"):
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        state = {"next": 0}

        def get(i):
            if i != state["next"]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
            state["next"] = i + 1
            if not ok:
                raise IndexError(i)
            return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f

        return n, get, fps
    raise ValueError(f"unsupported file type: {ext}")


def load_video(path, fps_default=None, max_side=None, max_seconds=None, time_axis="auto"):
    """Read a video frame by frame, shrinking each frame as it is read, so memory stays small.

    Returns ``(frames, fps, scale)``: frames are float32 in [0, 1] with shape (T, h, w), and
    ``scale`` = new size / original size (pass it to ``analyze(load_scale=...)`` so amplitudes
    come back in original-image pixels).
    """
    max_side = max_side or ANALYSIS["max_side_px"]
    max_seconds = max_seconds or ANALYSIS["max_seconds"]
    n, get, fps_file = open_video(path, time_axis)
    fps = fps_file or fps_default
    if fps is None:
        raise ValueError("unknown frame rate: pass fps_default")
    n_use = min(n, int(round(max_seconds * fps)))
    first = np.asarray(get(0), np.float32)
    chan = None
    if first.ndim == 3:  # (C, Y, X): keep the channel with the most contrast
        chan = int(np.argmax([first[c].var() for c in range(first.shape[0])]))
        first = first[chan]
    H, W = first.shape
    s = min(1.0, max_side / max(H, W))
    size = (max(8, round(W * s)), max(8, round(H * s)))
    out = np.empty((n_use, size[1], size[0]), np.float32)
    for i in range(n_use):
        f = np.asarray(get(i), np.float32)
        if chan is not None:
            f = f[chan]
        out[i] = cv2.resize(f, size, interpolation=cv2.INTER_AREA) if s < 1.0 else f
    sample = out[:: max(1, n_use // 50)]
    lo, hi = np.percentile(sample, [0.5, 99.5])
    np.clip((out - lo) / max(hi - lo, 1e-6), 0, 1, out=out)
    log.info("loaded %s: %d of %d frames, %dx%d -> %dx%d, fps %s", Path(path).name, n_use, n, H, W, size[1], size[0], fps)
    return out, float(fps), s


def resize_frames(frames: np.ndarray, max_side: int):
    """Shrink a (T, H, W) stack so its longer side is at most ``max_side``. Returns (frames, scale)."""
    T, H, W = frames.shape
    s = min(1.0, max_side / max(H, W))
    if s >= 1.0:
        return frames, 1.0
    size = (max(8, round(W * s)), max(8, round(H * s)))
    return np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames]), s


def find_videos(folder) -> list[Path]:
    """All supported video files under ``folder``, sorted."""
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in VIDEO_EXT and p.is_file())
