"""Build the dashboard's sample images (web/samples/) from the locally downloaded datasets.

* ``series``: one LIVECell imaging position (A172, test split) every 8 h, so the
  growth curve and forecast can be tried without your own data.
* ``halo``: one Glioma C6 10x frame, downscaled 2x, with the strong halos of
  raw phase contrast.

Both datasets are CC BY-NC 4.0: redistribution is allowed non-commercially with
attribution and an indication of changes, which web/samples/README.md gives.

    python scripts/make_web_samples.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from phaseqc.datasets import load_dataset

OUT = Path(__file__).resolve().parents[1] / "web" / "samples"
SERIES = ("A172", "C7", 1, 1)  # cell type, well, position, crop
SERIES_EVERY_H = 8
HALO_IMAGE = "spec_24h_10x_31.tif"

README = """# Sample images

Small samples so the dashboard can be tried without your own data.

* `series_*.png`: LIVECell (Edlund et al., *Nature Methods* 18, 1038-1045, 2021,
  https://sartorius-research.github.io/LIVECell/), A172 cells, test split, well C7,
  position 1, crop 1, one frame every 8 hours. Licence: CC BY-NC 4.0
  (https://creativecommons.org/licenses/by-nc/4.0/). Changes: converted from TIFF to PNG.
* `halo_glioma.png`: Glioma C6 dataset (Malashin et al. 2025,
  https://zenodo.org/records/17352019), image spec_24h_10x_31, rat C6 glioma cells,
  10x phase contrast. Licence: CC BY-NC 4.0. Changes: converted to grey, downscaled 2x
  (pixel size about 0.88 um), saved as PNG.

These files may be used only non-commercially, with the attribution above.
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cell_type, well, pos, crop = SERIES
    frames = sorted(
        (
            s
            for s in load_dataset("livecell-test")
            if s.meta["cell_type"] == cell_type
            and s.meta["well"] == well
            and s.meta["position"] == pos
            and s.meta["crop"] == crop
        ),
        key=lambda s: s.meta["time_h"],
    )
    frames = [s for s in frames if round(s.meta["time_h"]) % SERIES_EVERY_H == 0]
    names = []
    for s in frames:
        name = f"series_{int(round(s.meta['time_h'])):03d}h.png"
        cv2.imwrite(str(OUT / name), (s.load_image() * 255).round().astype(np.uint8))
        names.append(name)

    (halo,) = load_dataset("glioma-spec-test", names={HALO_IMAGE})
    img = halo.load_image()
    small = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / "halo_glioma.png"), (small * 255).round().astype(np.uint8))

    manifest = {
        "series": {"files": names, "pixel_size_um": 1.243, "interval_h": SERIES_EVERY_H},
        "halo": {
            "files": ["halo_glioma.png"],
            "pixel_size_um": round(halo.meta["pixel_size_um"] * 2, 3),
            "interval_h": 0,
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.iterdir()) / 1e6
    print(f"wrote {len(names)} series frames + 1 halo image to {OUT} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
