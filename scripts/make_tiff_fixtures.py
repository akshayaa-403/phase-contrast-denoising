"""Write small synthetic TIFF fixtures (every format variant web/tiff.js supports) and their expected pixels.

python scripts/make_tiff_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile

from phaseqc.io import to_gray01

OUT = Path(__file__).resolve().parents[1] / "web" / "tests" / "fixtures"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    base = rng.random((23, 37))
    variants = {
        "u8_none": (np.uint8, {}),
        "u8_lzw": (np.uint8, {"compression": "lzw"}),
        "u8_lzw_pred": (np.uint8, {"compression": "lzw", "predictor": 2}),
        "u16_lzw_pred": (np.uint16, {"compression": "lzw", "predictor": 2}),
        "u16_deflate": (np.uint16, {"compression": "zlib"}),
        "rgb8_lzw": ("rgb", {"compression": "lzw"}),
    }
    expected = {}
    for name, (dtype, kw) in variants.items():
        if dtype == "rgb":
            arr = (np.stack([base, base**2, np.sqrt(base)], axis=-1) * 255).astype(np.uint8)
            tifffile.imwrite(OUT / f"{name}.tif", arr, photometric="rgb", **kw)
        else:
            arr = (base * np.iinfo(dtype).max).astype(dtype)
            tifffile.imwrite(OUT / f"{name}.tif", arr, photometric="minisblack", **kw)
        expected[name] = to_gray01(arr).ravel().round(6).tolist()
    (OUT / "expected.json").write_text(json.dumps({"w": 37, "h": 23, "pixels": expected}), encoding="utf-8")
    print(f"wrote {len(variants)} fixtures to {OUT}")


if __name__ == "__main__":
    main()
