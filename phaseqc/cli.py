"""Command-line entry point: ``phaseqc <command>`` (or ``python -m phaseqc``).

Commands for lab use: ``analyze`` (a folder of your images -> confluence,
counts, usability, growth curves) and ``usability-calibrate`` (fixed
usability limits from your own good images). Commands for the evaluation: ``eval``,
``inspect``, ``tune``, ``counts``, ``usability-eval``, ``export-web``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from phaseqc.cleanup import METHODS, CleanupParams, clean
from phaseqc.datasets import available_datasets, load_dataset
from phaseqc.evaluate import evaluate, summarize, summary_markdown, write_results
from phaseqc.scale import mask_to_working_scale, to_working_scale
from phaseqc.segment import FAST_SEGMENTERS, SEGMENTERS


def params_from_args(a: argparse.Namespace) -> CleanupParams:
    return CleanupParams(
        method=a.method,
        illumination_um=a.illumination_um,
        halo_um=a.halo_um,
        strength=a.strength,
        smoothness=a.smoothness,
        iterations=a.iterations,
    )


def add_cleanup_args(p: argparse.ArgumentParser) -> None:
    d = CleanupParams()
    g = p.add_argument_group("clean-up settings (micrometres)")
    g.add_argument("--method", default=d.method, choices=METHODS)
    g.add_argument("--illumination-um", type=float, default=d.illumination_um)
    g.add_argument("--halo-um", type=float, default=d.halo_um)
    g.add_argument("--strength", type=float, default=d.strength)
    g.add_argument("--smoothness", type=float, default=d.smoothness)
    g.add_argument("--iterations", type=int, default=d.iterations)


def cmd_eval(a: argparse.Namespace) -> None:
    params = params_from_args(a)
    rows = evaluate(
        a.datasets,
        a.segmenters,
        a.methods,
        params,
        root=a.data_root,
        limit=a.limit,
        workers=a.workers,
        crop=a.crop,
    )
    summary = summarize(rows, n_boot=a.n_boot)
    out = write_results(rows, summary, a.out, params, sys.argv)
    print(summary_markdown(summary))
    print(f"\nwritten to {out}")


def _to_u8(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, [0.5, 99.5])
    return (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def cmd_inspect(a: argparse.Namespace) -> None:
    """Panels per image: raw | cleaned, reference outline yellow, segmenter outline magenta."""
    params = params_from_args(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in load_dataset(a.dataset, root=a.data_root, limit=a.n):
        px = float(s.meta["pixel_size_um"])
        raw = to_working_scale(s.load_image(), px)
        ref = mask_to_working_scale(s.mask, px).astype(np.uint8)
        tiles = []
        for img in (raw, clean(raw, params)):
            tile = cv2.cvtColor(_to_u8(img), cv2.COLOR_GRAY2BGR)
            c_ref, _ = cv2.findContours(ref, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(tile, c_ref, -1, (0, 255, 255), 1)
            pred = SEGMENTERS[a.segmenter](img).astype(np.uint8)
            c_pred, _ = cv2.findContours(pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(tile, c_pred, -1, (255, 0, 255), 1)
            tiles.append(tile)
        cv2.imwrite(str(out / f"{Path(s.name).stem}.png"), np.hstack(tiles))
    print(f"panels written to {out}")


def cmd_analyze(a: argparse.Namespace) -> None:
    from phaseqc.analyze import analyze_folder, write_analysis

    r = analyze_folder(
        a.folder,
        a.pixel_size,
        segmenter=a.segmenter,
        params=params_from_args(a),
        count=a.count,
        interval_h=a.interval_h,
        target_confluence_pct=a.target,
        thresholds=_load_thresholds(a.thresholds),
    )
    out = write_analysis(r, a.out)
    print(f"{r['n_images']} images ({r['n_usable']} usable; {r['usability_mode']}) -> {out}")
    for row in r["images"]:
        flag = "" if row["usable"] else f"  [{row['problems']}]"
        extra = f"  cells={row['cell_count']}" if "cell_count" in row else ""
        print(
            f"  {row['file']}: t={row['time_h']:.1f} h  confluence={row['confluence_pct']:.1f}%{extra}{flag}"
        )
    g = r["growth"]
    if g and g["hours_after_last_frame_to_target"] is not None:
        print(
            f"forecast: {g['target_confluence_pct']:.0f}% confluence about {g['hours_after_last_frame_to_target']:.1f} h after the last frame"
        )
    elif g:
        print(f"forecast: the fitted curve levels off below {g['target_confluence_pct']:.0f}%")


def _load_thresholds(path: str | None):
    if not path:
        return None
    from phaseqc.usability import UsabilityThresholds

    return UsabilityThresholds(**json.loads(Path(path).read_text(encoding="utf-8")))


def cmd_usability_calibrate(a: argparse.Namespace) -> None:
    from phaseqc.analyze import list_images
    from phaseqc.io import read_image
    from phaseqc.usability import calibrate, scores

    files = list_images(a.folder)
    if len(files) < 5:
        raise SystemExit("give at least 5 known-good images (20+ is better)")
    rows = [scores(to_working_scale(read_image(f), a.pixel_size)) for f in files]
    t = calibrate(rows)
    Path(a.out).write_text(json.dumps(t.as_dict(), indent=2), encoding="utf-8")
    print(f"thresholds from {len(rows)} images -> {a.out}")
    print(json.dumps(t.as_dict(), indent=1))


def cmd_counts(a: argparse.Namespace) -> None:
    from phaseqc.experiments import run_counts

    s = run_counts(a.sources, params_from_args(a), a.out, root=a.data_root, workers=a.workers, every=a.every)
    print(
        json.dumps(
            {k: {kk: vv for kk, vv in v.items() if kk != "growth"} for k, v in s["datasets"].items()},
            indent=1,
        )
    )


def cmd_usability(a: argparse.Namespace) -> None:
    from phaseqc.experiments import run_usability

    s = run_usability(a.out, root=a.data_root)
    print(json.dumps(s, indent=1))


def cmd_export(a: argparse.Namespace) -> None:
    from phaseqc.report import export

    ev = export(a.results, a.web_out, a.text)
    print(
        f"evidence: {len(ev['confluence'])} confluence rows, {len(ev['counts'])} count rows -> {a.web_out} and docs/RESULTS.md"
    )


def cmd_calibrate(a: argparse.Namespace) -> None:
    from phaseqc.tune import calibrate_local_contrast

    r = calibrate_local_contrast(a.dataset, root=a.data_root, workers=a.workers, out_dir=a.out)
    for inp, b in r["best"].items():
        print(f"{inp}: sigma={b['sigma']} epsilon={b['epsilon']} -> {b['mean_abs_error_pp']:.2f} pp")


def cmd_tune(a: argparse.Namespace) -> None:
    from phaseqc.tune import tune

    r = tune(a.dataset, root=a.data_root, workers=a.workers, out_dir=a.out)
    print(f"best: {r['best']}  (raw {r['raw_mean_abs_error_pp']:.3f} pp)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="phaseqc", description=__doc__)
    p.add_argument(
        "--data-root", default=None, help="dataset folder (default: $PHASEQC_DATA or ~/data/phase-contrast)"
    )
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("eval", help="raw-vs-cleaned confluence evaluation on a benchmark dataset")
    e.add_argument("--datasets", nargs="+", required=True, choices=available_datasets())
    e.add_argument("--segmenters", nargs="+", default=list(FAST_SEGMENTERS), choices=list(SEGMENTERS))
    e.add_argument(
        "--methods", nargs="+", default=["restore"], choices=METHODS, help="clean-ups compared with raw"
    )
    e.add_argument("--out", required=True)
    e.add_argument("--limit", type=int, default=None, help="only the first N images per dataset")
    e.add_argument(
        "--crop", type=int, default=None, choices=[1, 2, 3, 4], help="LIVECell: only this crop of each frame"
    )
    e.add_argument("--workers", type=int, default=1)
    e.add_argument("--n-boot", type=int, default=2000)
    add_cleanup_args(e)
    e.set_defaults(func=cmd_eval)

    i = sub.add_parser("inspect", help="save visual panels for a few images")
    i.add_argument("--dataset", required=True, choices=available_datasets())
    i.add_argument("--segmenter", default="threshold", choices=list(SEGMENTERS))
    i.add_argument("--n", type=int, default=4)
    i.add_argument("--out", required=True)
    add_cleanup_args(i)
    i.set_defaults(func=cmd_inspect)

    t = sub.add_parser("tune", help="grid-search restoration settings on the tuning split")
    t.add_argument("--dataset", default="livecell-val", choices=available_datasets())
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--out", default="results/tuning")
    t.set_defaults(func=cmd_tune)

    an = sub.add_parser("analyze", help="analyse a folder of your own images")
    an.add_argument("folder")
    an.add_argument("--pixel-size", type=float, required=True, help="micrometres per pixel of your images")
    an.add_argument("--out", required=True)
    an.add_argument("--segmenter", default="local_contrast_calibrated", choices=list(SEGMENTERS))
    an.add_argument(
        "--thresholds",
        default=None,
        help="usability thresholds JSON from usability-calibrate (default: compare frames within the folder)",
    )
    an.add_argument("--count", action="store_true", help="also count cells with Cellpose (slower)")
    an.add_argument("--interval-h", type=float, default=None, help="hours between frames (else file times)")
    an.add_argument("--target", type=float, default=80.0, help="confluence %% to forecast")
    add_cleanup_args(an)
    an.set_defaults(func=cmd_analyze)

    c = sub.add_parser("counts", help="Cellpose counts raw vs cleaned against reference counts")
    c.add_argument("--sources", nargs="+", default=["A172", "A549", "L929"], choices=["A172", "A549", "L929"])
    c.add_argument("--out", required=True)
    c.add_argument("--workers", type=int, default=6)
    c.add_argument("--every", type=int, default=1, help="keep every Nth time point per well")
    add_cleanup_args(c)
    c.set_defaults(func=cmd_counts)

    u = sub.add_parser("usability-eval", help="calibrate usability thresholds and test on synthetic defects")
    u.add_argument("--out", required=True)
    u.set_defaults(func=cmd_usability)

    uc = sub.add_parser(
        "usability-calibrate", help="fixed usability thresholds from your own known-good images"
    )
    uc.add_argument("folder")
    uc.add_argument("--pixel-size", type=float, required=True, help="micrometres per pixel of your images")
    uc.add_argument("--out", default="usability_thresholds.json")
    uc.set_defaults(func=cmd_usability_calibrate)

    cal = sub.add_parser("calibrate", help="calibrate the local-contrast segmenter on the tuning split")
    cal.add_argument("--dataset", default="livecell-val", choices=available_datasets())
    cal.add_argument("--workers", type=int, default=8)
    cal.add_argument("--out", default="results/calibration")
    cal.set_defaults(func=cmd_calibrate)

    x = sub.add_parser("export-web", help="collect results into web/data/evidence.json and docs/RESULTS.md")
    x.add_argument("--results", default="results")
    x.add_argument("--web-out", default="web/data/evidence.json")
    x.add_argument("--text", default="docs/evidence_text.json")
    x.set_defaults(func=cmd_export)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
