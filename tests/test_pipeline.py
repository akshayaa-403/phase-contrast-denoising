"""The measurement pipeline on synthetic videos with known truth, and the video readers."""

import cv2
import numpy as np
import pytest

from cardiomotion import analyze, load_video, make_flow
from cardiomotion.synthetic import evaluate_synthetic, synth_video


@pytest.fixture(scope="module")
def farneback():
    return make_flow("farneback")


def test_regular_rhythm_is_measured_accurately(farneback):
    frames, truth = synth_video(seed=3, rhythm="regular", fps=40, noise=0.02)
    ev, s, beats, _ = evaluate_synthetic(frames, truth, farneback)
    assert ev["beat_f1"] == 1.0
    assert ev["rate_error_pct"] < 2
    assert ev["amplitude_error_pct"] < 15
    assert ev["cd_error_ms"] < 40
    assert not s["irregular"]


def test_stage_drift_does_not_create_or_hide_beats(farneback):
    frames, truth = synth_video(seed=4, rhythm="regular", fps=40, noise=0.02, drift_px_s=3.0)
    ev, *_ = evaluate_synthetic(frames, truth, farneback)
    assert ev["beat_f1"] == 1.0
    assert ev["amplitude_error_pct"] < 25


def test_skipped_beats_are_flagged_irregular(farneback):
    frames, truth = synth_video(seed=5, rhythm="skipped", fps=40, duration=10)
    ev, s, *_ = evaluate_synthetic(frames, truth, farneback)
    assert ev["beat_f1"] > 0.9
    assert s["irregular"]


def test_still_video_known_limitation(farneback):
    """KNOWN LIMITATION (frozen analysis_v1): beats are peaks that are large relative to the trace's
    own range, with no absolute motion floor, so pure noise still yields 'beats'. Their amplitude
    gives them away: hundreds of times smaller than real contractions. Check amplitude before
    trusting the beat count of a recording that might not be beating."""
    rng = np.random.default_rng(0)
    frames = np.clip(0.5 + rng.normal(0, 0.01, (80, 64, 64)), 0, 1).astype(np.float32)
    s, beats, _ = analyze(frames, 40.0, flow=farneback)
    assert len(beats) > 1  # documents the limitation; a future analysis_v2 with a floor should flip this
    assert s["amplitude"] < 0.05  # real beats in the synthetic tests are ~1 px or more


@pytest.mark.parametrize("fmt", ["npy_tyx", "npy_yxt", "tif", "avi"])
def test_readers_return_the_same_rhythm(tmp_path, fmt, farneback):
    frames, truth = synth_video(seed=6, H=120, W=200, fps=30, duration=6, rhythm="regular")
    u16 = (frames * 60000).astype(np.uint16)
    if fmt == "npy_tyx":
        path = tmp_path / "v.npy"
        np.save(path, u16)
    elif fmt == "npy_yxt":
        path = tmp_path / "v.npy"
        np.save(path, np.moveaxis(u16, 0, -1).copy())
    elif fmt == "tif":
        tifffile = pytest.importorskip("tifffile")
        path = tmp_path / "v.tif"
        tifffile.imwrite(path, u16)
    else:
        path = tmp_path / "v.avi"
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (200, 120), False)
        for f in (frames * 255).astype(np.uint8):
            w.write(f)
        w.release()
    loaded, fps, scale = load_video(path, fps_default=30)
    assert loaded.shape == frames.shape and fps == 30 and scale == 1.0
    s, *_ = analyze(loaded, fps, flow=farneback)
    assert abs(s["beat_rate_bpm"] - truth["rate_bpm"]) / truth["rate_bpm"] < 0.05


def test_large_frames_are_shrunk_on_read(tmp_path):
    big = np.random.default_rng(1).integers(0, 255, (10, 600, 1400), dtype=np.uint8)
    np.save(tmp_path / "big.npy", big)
    frames, _, scale = load_video(tmp_path / "big.npy", fps_default=10, max_side=512)
    assert max(frames.shape[1:]) <= 512 and scale == pytest.approx(512 / 1400)
