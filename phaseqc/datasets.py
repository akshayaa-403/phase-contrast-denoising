"""Loaders for the public benchmark datasets, all exposed as the same ``Sample``.

Every dataset is annotated in COCO format: each cell is a polygon. We turn the
polygons into a binary *foreground mask* (True wherever any annotated cell is),
which is the reference for confluence, and keep the number of annotated cells.

Datasets and why each is used:

* **LIVECell** (Incucyte S3, 10x, vendor-processed "HD phase", weak halos).
  ``livecell-val`` is the only data used to choose settings; ``livecell-test``
  is held out for the headline numbers.
* **Glioma C6** (BestScope, raw phase contrast, strong halos). Never used for
  tuning; this is the cross-microscope test.
* **EVICAN** evaluation set (Olympus / Leica / Keyence, mixed phase contrast and
  bright-field, small crops). Secondary cross-microscope test, only on images
  reviewed as phase contrast before any results are computed.

Where the data lives is set by the ``PHASEQC_DATA`` environment variable
(default ``~/data/phase-contrast``); the sub-paths below match the layout the
datasets unpack to.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from phaseqc.io import read_image

DEFAULT_DATA_ROOT = Path.home() / "data" / "phase-contrast"

#: dataset name -> (annotation json, image folder, cell category names, source tag)
LAYOUT: dict[str, tuple[str, str, frozenset[str], str]] = {
    "livecell-val": (
        "livecell/annotations/livecell_coco_val.json",
        "livecell/images/livecell_train_val_images",
        frozenset({"cell"}),
        "livecell",
    ),
    "livecell-test": (
        "livecell/annotations/livecell_coco_test.json",
        "livecell/images/livecell_test_images",
        frozenset({"cell"}),
        "livecell",
    ),
    **{
        f"glioma-spec-{split}": (
            f"glioma_c6/dataset/spec/{split}/anno_{split}.json",
            f"glioma_c6/dataset/spec/{split}/images",
            frozenset({"cellA", "cellB"}),  # "soma" outlines sit inside cells; not extra area
            "glioma",
        )
        for split in ("train", "valid", "test")
    },
    "glioma-gen": (
        "glioma_c6/dataset/gen/anno_gen.json",
        "glioma_c6/dataset/gen/images",
        frozenset({"cell"}),
        "glioma",
    ),
    **{
        f"evican-{level}": (
            f"doi-10.17617-3.ajbv1s/annotations_EVICAN2/instances_eval2019_{level}_EVICAN2.json",
            "doi-10.17617-3.ajbv1s/Images/EVICAN_eval2019",
            frozenset({"Cell"}),  # category "Nucleus" is excluded
            "evican",
        )
        for level in ("easy", "medium", "difficult")
    },
}

_LIVECELL_NAME = re.compile(
    r"(?P<cell_type>[^_]+)_Phase_(?P<well>[A-Z]\d+)_(?P<position>\d+)_"
    r"(?P<d>\d+)d(?P<h>\d+)h(?P<m>\d+)m_(?P<crop>\d+)\.tif$"
)


def data_root(root: str | Path | None = None) -> Path:
    """Resolve the data folder: explicit argument, else ``$PHASEQC_DATA``, else the default."""
    if root is not None:
        return Path(root)
    env = os.environ.get("PHASEQC_DATA")
    return Path(env) if env else DEFAULT_DATA_ROOT


@dataclass
class Sample:
    """One annotated image.

    ``mask`` is True on every pixel covered by an annotated cell. ``group`` is
    the unit of independent evidence for confidence intervals: frames from the
    same well and imaging position are not independent of each other, so they
    share a group.
    """

    dataset: str
    name: str
    group: str
    image_path: Path
    mask: np.ndarray
    n_cells: int
    meta: dict = field(default_factory=dict)

    @property
    def confluence(self) -> float:
        """Reference confluence: annotated fraction of the image area."""
        return float(self.mask.mean())

    def load_image(self) -> np.ndarray:
        img = read_image(self.image_path)
        if img.shape != self.mask.shape:
            raise ValueError(f"{self.name}: image {img.shape} does not match annotation {self.mask.shape}")
        return img


def polygons_to_mask(
    segmentations: list, height: int, width: int, out: np.ndarray | None = None
) -> np.ndarray:
    """Rasterise COCO polygons (flat ``[x1, y1, x2, y2, ...]`` lists) into a uint8 mask."""
    mask = np.zeros((height, width), np.uint8) if out is None else out
    for seg in segmentations:
        if isinstance(seg, dict):
            raise NotImplementedError("RLE-encoded COCO masks are not used by any supported dataset")
        for poly in seg:
            pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
            if len(pts) >= 3:
                cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask


def parse_livecell_name(name: str) -> dict:
    """Split a LIVECell file name into cell type, well, position, hours since start and crop."""
    m = _LIVECELL_NAME.match(name)
    if not m:
        raise ValueError(f"not a LIVECell file name: {name}")
    g = m.groupdict()
    hours = int(g["d"]) * 24 + int(g["h"]) + int(g["m"]) / 60
    return {
        "cell_type": g["cell_type"],
        "well": g["well"],
        "position": int(g["position"]),
        "time_h": hours,
        "crop": int(g["crop"]),
    }


#: Pixel sizes in micrometres. Only LIVECell's is derived from published numbers
#: (1.75 mm field over 1408 px). The rest are estimates, documented in
#: docs/DATA.md: Glioma C6 from its 2592x1944 camera (2.2 um sensor pixels behind
#: an assumed 0.5x adapter), cross-checked against annotated cell sizes; EVICAN
#: images were resized by its authors, so only a rough dataset-wide value exists.
PIXEL_SIZE_UM = {
    "livecell": 1.243,
    "glioma-10x": 0.44,
    "glioma-20x": 0.22,
    "evican": 0.5,
}


def _meta_for(source: str, name: str) -> tuple[dict, str]:
    """Per-dataset metadata (including pixel size) and the independence group for one file."""
    stem = Path(name).stem
    if source == "livecell":
        meta = parse_livecell_name(name)
        meta["pixel_size_um"] = PIXEL_SIZE_UM["livecell"]
        return meta, f"{meta['cell_type']}_{meta['well']}_{meta['position']}"
    if source == "glioma":
        parts = stem.split("_")  # e.g. spec_24h_10x_31
        meta = {"time": parts[1], "magnification": parts[2]}
        meta["pixel_size_um"] = PIXEL_SIZE_UM[f"glioma-{parts[2]}"]
        return meta, stem
    if source == "evican":
        return {"cell_line": stem.split("_", 1)[1], "pixel_size_um": PIXEL_SIZE_UM["evican"]}, stem
    return {}, stem


def _index_images(folder: Path) -> dict[str, Path]:
    """Map file name -> path for every file under ``folder`` (LIVECell nests by cell type)."""
    index: dict[str, Path] = {}
    for dirpath, _, files in os.walk(folder):
        for f in files:
            index[f] = Path(dirpath) / f
    return index


def available_datasets() -> list[str]:
    return sorted(LAYOUT)


def load_dataset(
    name: str,
    root: str | Path | None = None,
    limit: int | None = None,
    names: set[str] | None = None,
) -> Iterator[Sample]:
    """Yield the annotated samples of one dataset.

    ``limit`` keeps only the first N images (in sorted file-name order, so the
    subset is reproducible); ``names`` keeps only the listed file names.
    """
    if name not in LAYOUT:
        raise KeyError(f"unknown dataset {name!r}; choose from {available_datasets()}")
    ann_rel, img_rel, cell_names, source = LAYOUT[name]
    base = data_root(root)
    ann_path, img_dir = base / ann_rel, base / img_rel
    if not ann_path.is_file():
        raise FileNotFoundError(f"{name}: annotation file not found at {ann_path} (set PHASEQC_DATA?)")

    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    cat_ids = {c["id"] for c in coco["categories"] if c["name"] in cell_names}
    by_image: dict[int, list] = {}
    for a in coco["annotations"]:
        if a["category_id"] in cat_ids:
            by_image.setdefault(a["image_id"], []).append(a)
    files = _index_images(img_dir)

    images = sorted(coco["images"], key=lambda i: i["file_name"])
    if names is not None:
        images = [i for i in images if i["file_name"] in names]
    if limit is not None:
        images = images[:limit]
    for info in images:
        fname = info["file_name"]
        if fname not in files:
            raise FileNotFoundError(f"{name}: image {fname} listed in annotations but missing in {img_dir}")
        anns = by_image.get(info["id"], [])
        mask = np.zeros((info["height"], info["width"]), np.uint8)
        for a in anns:
            polygons_to_mask([a["segmentation"]], info["height"], info["width"], out=mask)
        meta, group = _meta_for(source, fname)
        yield Sample(
            dataset=name,
            name=fname,
            group=f"{name}:{group}",
            image_path=files[fname],
            mask=mask.astype(bool),
            n_cells=len(anns),
            meta=meta,
        )
