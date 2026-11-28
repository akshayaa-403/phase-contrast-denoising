"""Command-line entry point: ``phaseqc <command>`` (or ``python -m phaseqc``)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from phaseqc.cleanup import CleanupParams, clean
from phaseqc.datasets import available_datasets, load_dataset
from phaseqc.evaluate import evaluate, summarize, summary_markdown, write_results
from phaseqc.segment import SEGMENTERS


def _params_from_args(a: argparse.Namespace) -> CleanupParams:
    return CleanupParams(
        illumination_sigma=a.illumination_sigma,
        halo_sigma_inner=a.halo_sigma_inner,
        halo_sigma_outer=a.halo_sigma_outer,
        halo_strength=a.halo_strength,
    )


def _add_cleanup_args(p: argparse.ArgumentParser) -> None:
    d = CleanupParams()
    g = p.add_argument_group("clean-up settings (pixels)")
    g.add_argument("--illumination-sigma", type=float, default=d.illumination_sigma)
    g.add_argument("--halo-sigma-inner", type=float, default=d.halo_sigma_inner)
    g.add_argument("--halo-sigma-outer", type=float, default=d.halo_sigma_outer)
    g.add_argument("--halo-strength", type=float, default=d.halo_strength)


def cmd_eval(a: argparse.Namespace) -> None:
    params = _params_from_args(a)
    rows = evaluate(a.datasets, a.segmenters, params, root=a.data_root, limit=a.limit, workers=a.workers)
    summary = summarize(rows, n_boot=a.n_boot)
    out = write_results(rows, summary, a.out, params, sys.argv)
    print(summary_markdown(summary))
    print(f"\nwritten to {out}")


def _to_u8(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, [0.5, 99.5])
    return (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def cmd_inspect(a: argparse.Namespace) -> None:
    """Save side-by-side panels: raw | cleaned | reference outline | each segmenter's mask."""
    params = _params_from_args(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in load_dataset(a.dataset, root=a.data_root, limit=a.n):
        raw = s.load_image()
        cleaned = clean(raw, params)
        tiles = []
        for img in (raw, cleaned):
            tile = cv2.cvtColor(_to_u8(img), cv2.COLOR_GRAY2BGR)
            contours, _ = cv2.findContours(s.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(tile, contours, -1, (0, 255, 255), 1)
            for name in a.segmenters:
                pred = SEGMENTERS[name](img).astype(np.uint8)
                c, _ = cv2.findContours(pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(tile, c, -1, (255, 0, 255), 1)
            tiles.append(tile)
        panel = np.hstack(tiles)
        if panel.shape[1] > 2400:
            f = 2400 / panel.shape[1]
            panel = cv2.resize(panel, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"{Path(s.name).stem}.png"), panel)
    print(f"panels written to {out} (yellow = reference, magenta = segmenter; left raw, right cleaned)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="phaseqc", description=__doc__)
    p.add_argument(
        "--data-root", default=None, help="dataset folder (default: $PHASEQC_DATA or ~/data/phase-contrast)"
    )
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("eval", help="raw-vs-cleaned confluence evaluation")
    e.add_argument("--datasets", nargs="+", required=True, choices=available_datasets())
    e.add_argument("--segmenters", nargs="+", default=list(SEGMENTERS), choices=list(SEGMENTERS))
    e.add_argument("--out", required=True, help="output folder for per_image.csv, summary.json, summary.md")
    e.add_argument("--limit", type=int, default=None, help="only the first N images per dataset")
    e.add_argument("--workers", type=int, default=1)
    e.add_argument("--n-boot", type=int, default=2000)
    _add_cleanup_args(e)
    e.set_defaults(func=cmd_eval)

    i = sub.add_parser("inspect", help="save visual panels for a few images")
    i.add_argument("--dataset", required=True, choices=available_datasets())
    i.add_argument("--segmenters", nargs="+", default=["threshold"], choices=list(SEGMENTERS))
    i.add_argument("--n", type=int, default=4)
    i.add_argument("--out", required=True)
    _add_cleanup_args(i)
    i.set_defaults(func=cmd_inspect)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
