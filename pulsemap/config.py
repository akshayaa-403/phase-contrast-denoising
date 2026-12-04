"""Analysis settings, frozen before any drug movie was analysed.

These values are byte-for-byte the ones in ``results/prereg/preregistration.json``
(SHA-256 ``9c1ca7b1...``). ``tests/test_config.py`` fails if they drift, so a
changed setting has to become a new, disclosed version rather than a silent edit.
"""

from __future__ import annotations

import hashlib
import json

ANALYSIS: dict = {
    "version": "analysis_v1",
    # frames are shrunk so the longer side is at most this many pixels (speed and memory)
    "max_side_px": 512,
    # analyse at most the first 20 s of each recording
    "max_seconds": 20,
    # subtract each frame's median motion: stage drift moves everything together, contraction is local
    "remove_global_shift": True,
    "farneback": {"pyr_scale": 0.5, "levels": 4, "winsize": 21, "iterations": 3, "poly_n": 7, "poly_sigma": 1.5},
    "raft_updates": 12,  # RAFT refinement iterations
    "reference_window_s": 0.20,  # stillness is judged over this window when finding resting frames
    "rest_percentile": 30,  # a resting frame must be among the stillest 30% of the recording
    "baseline_window_s": 5.0,  # rolling-minimum window that removes slow drift (longer than the slowest beat)
    "smooth_window_s": 0.06,  # light smoothing of the displacement trace
    "min_beat_interval_s": 0.25,  # two beats can't be closer than this (240 bpm)
    "min_prominence_frac": 0.30,  # a beat must rise at least this fraction of the trace's range
    "edge_frac": 0.10,  # onset / end of a beat = 10% of its height
    "relax_frac": 0.90,  # relaxation time = peak to 90% relaxed
    "irregular_ibi_dev": 0.30,  # a beat interval more than 30% off the median counts as irregular
    "irregular_cv": 0.15,  # a recording is irregular if IBI CV exceeds this, or any beat is irregular
    "match_tolerance_s": 0.10,  # synthetic evaluation: a detected beat matches a true one within this time
}

FROZEN_SHA256 = "9c1ca7b16f2959b50459d8917bfb436dbd10cd80314592b3028f78bbafaf0a59"


def config_hash(cfg: dict) -> str:
    """SHA-256 fingerprint of a settings dict (key order does not matter)."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
