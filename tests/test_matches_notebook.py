"""The package must compute exactly what the notebook computed in the Colab run.

The notebook is the frozen record of the analysis; the package is the same code split into modules.
This test runs the notebook's own function cells and compares their output with the package's on
synthetic videos, so the two cannot silently drift apart.
"""

import json
import types

import numpy as np
import pytest

import cardiomotion.synthetic as pkg_synth
from cardiomotion import make_flow

PRELUDE = """
import os, io, json, time, math, hashlib, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d, minimum_filter1d
"""

# function-only cells of the notebook, recognised by their content
MARKERS = [
    "ANALYSIS = {",
    "def open_video(",
    "class FarnebackFlow",
    "def detect_beats(",
    "def bootstrap_ci(",
    "def synth_video(",
]


@pytest.fixture(scope="module")
def nb(notebook_path):
    cells = json.load(open(notebook_path, encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    g = {"__name__": "notebook"}
    exec(PRELUDE, g)
    # RaftFlow's decorator needs torch at definition time; it is never called here
    g["torch"] = types.SimpleNamespace(no_grad=lambda: lambda f: f)
    g["F"], g["DEVICE"] = None, "cpu"
    for marker in MARKERS:
        src = [c for c in code if marker in c]
        assert len(src) == 1, f"notebook cell with {marker!r} not found exactly once"
        exec(src[0], g)
    return g


SKIP = {"ms_per_frame"}  # wall-clock timing


@pytest.mark.parametrize(
    "kw",
    [
        {"seed": 11, "rhythm": "regular", "fps": 40, "noise": 0.03},
        {"seed": 12, "rhythm": "extra", "fps": 20, "noise": 0.06, "drift_px_s": 1.0},
        {"seed": 13, "rhythm": "skipped", "fps": 80, "noise": 0.01, "drift_px_s": 3.0, "duration": 6},
    ],
)
def test_same_numbers_as_notebook(nb, kw):
    frames_nb, truth_nb = nb["synth_video"](**kw)
    frames_pkg, truth_pkg = pkg_synth.synth_video(**kw)
    np.testing.assert_array_equal(frames_nb, frames_pkg)

    ev_nb, s_nb, beats_nb, _ = nb["evaluate_synthetic"](frames_nb, truth_nb, nb["make_flow"]("farneback"))
    ev_pkg, s_pkg, beats_pkg, _ = pkg_synth.evaluate_synthetic(frames_pkg, truth_pkg, make_flow("farneback"))

    assert beats_nb == beats_pkg
    for k in s_nb.keys() - SKIP:
        assert s_nb[k] == s_pkg[k] or (np.isnan(s_nb[k]) and np.isnan(s_pkg[k])), k
    for k in ev_nb.keys() - SKIP:
        assert ev_nb[k] == ev_pkg[k] or (np.isnan(ev_nb[k]) and np.isnan(ev_pkg[k])), k


def test_same_settings_as_notebook(nb):
    from cardiomotion.config import ANALYSIS

    assert nb["ANALYSIS"] == ANALYSIS
