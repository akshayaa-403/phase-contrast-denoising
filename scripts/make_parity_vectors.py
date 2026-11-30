"""Write web/tests/vectors.json: Python reference outputs for the JavaScript parity test.

Inputs are synthetic phase-contrast images generated from the imaging model
(no dataset images are redistributed). For each input we store every stage the
browser recomputes: background level, working-scale resampling, each clean-up,
both fast segmenters and the usability scores.

    python scripts/make_parity_vectors.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from phaseqc.cleanup import METHODS, CleanupParams, background_level, clean
from phaseqc.metrics import confluence
from phaseqc.scale import to_working_scale
from phaseqc.segment import FAST_SEGMENTERS, SEGMENTERS
from phaseqc.usability import check_batch, scores

OUT = Path(__file__).resolve().parents[1] / "web" / "tests" / "vectors.json"


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()


def synthetic(seed: int, w: int, h: int, n_cells: int, gradient: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.zeros((h, w), np.float32)
    for _ in range(n_cells):
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        axes = (int(rng.integers(6, 20)), int(rng.integers(5, 14)))
        cv2.ellipse(
            f, (int(cx), int(cy)), axes, float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(0.15, 0.3)), -1
        )
    f *= 1 + 0.25 * cv2.GaussianBlur(rng.normal(size=f.shape).astype(np.float32), (0, 0), 1.0)
    img = 0.5 - (f - cv2.GaussianBlur(f, (0, 0), 4.0))
    img *= np.linspace(1 - gradient, 1 + gradient, w, dtype=np.float32)[None, :]
    img += rng.normal(0, 0.01, img.shape).astype(np.float32)
    return np.clip(img, 0, 1).astype(np.float32)


def main() -> None:
    cases = []
    for seed, (w, h, n, grad) in enumerate([(150, 110, 18, 0.0), (170, 120, 40, 0.15)]):
        img = synthetic(seed, w, h, n, grad)
        case = {"w": w, "h": h, "input": b64(img), "background_level": background_level(img), "methods": {}}
        for m in METHODS:
            out = clean(img, CleanupParams(method=m))
            entry = {"out": b64(out), "segment": {}}
            for s in (*FAST_SEGMENTERS, "local_contrast_calibrated"):
                mask = SEGMENTERS[s](out)
                packed = base64.b64encode(mask.astype(np.uint8).tobytes()).decode()
                entry["segment"][s] = {"mask": packed, "confluence": confluence(mask)}
            case["methods"][m] = entry
        case["usability"] = scores(img)
        case["resize"] = {}
        for px in (0.62, 2.0):
            r = to_working_scale(img, px)
            case["resize"][str(px)] = {"w": r.shape[1], "h": r.shape[0], "data": b64(r)}
        cases.append(case)
    # Batch usability rule: a run of similar frames with a few planted outliers.
    rng = np.random.default_rng(7)
    batch = [
        {
            "sharpness": float(rng.normal(0.5, 0.02)),
            "illumination_unevenness": float(rng.normal(0.01, 0.001)),
            "clipped_fraction": 0.0,
            "dynamic_range": float(rng.normal(0.3, 0.01)),
        }
        for _ in range(12)
    ]
    batch[3]["sharpness"] = 0.2
    batch[7]["illumination_unevenness"] = 0.05
    batch[9]["clipped_fraction"] = 0.2
    batch[10]["dynamic_range"] = 0.1
    usability_batch = {"rows": batch, "problems": check_batch(batch)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"params": CleanupParams().as_dict(), "cases": cases, "batch": usability_batch}),
        encoding="utf-8",
    )
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
