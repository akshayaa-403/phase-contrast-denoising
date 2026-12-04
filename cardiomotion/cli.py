"""Command line.

cardiomotion analyze VIDEO [--fps 30] [--method farneback|raft] [--arrows out.mp4]
cardiomotion effects results/drug_movies.csv results/prereg/preregistration.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys


def _analyze(args) -> int:
    from .flow import make_flow
    from .motion import analyze
    from .video import load_video

    frames, fps, scale = load_video(args.video, fps_default=args.fps)
    flow = make_flow(args.method)
    s, beats, tr = analyze(frames, fps, flow=flow, load_scale=scale)
    clean = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in s.items()}
    print(json.dumps(clean, indent=2, default=float))
    if args.arrows:
        from .plots import arrow_video

        arrow_video(args.arrows, tr, flow)
        print(f"arrow video written to {args.arrows}", file=sys.stderr)
    return 0


def _effects(args) -> int:
    import pandas as pd

    from .config import config_hash
    from .stats import drug_effects

    prereg = json.load(open(args.prereg, encoding="utf-8"))
    if prereg["analysis_config_sha256"] != config_hash(prereg["analysis_config"]):
        print("warning: preregistration file's settings do not match its own fingerprint", file=sys.stderr)
    table = drug_effects(pd.read_csv(args.drug_movies), prereg["expectations"])
    print(table.round(3).to_string(index=False))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="cardiomotion", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="measure beats in one video")
    a.add_argument("video")
    a.add_argument("--fps", type=float, default=None, help="frame rate, if the file does not record one")
    a.add_argument("--method", choices=["farneback", "raft"], default="farneback")
    a.add_argument("--arrows", default=None, help="also write a motion-arrow video (needs the 'video' extra)")
    a.set_defaults(func=_analyze)
    e = sub.add_parser("effects", help="recompute the drug-effect table from per-movie results")
    e.add_argument("drug_movies")
    e.add_argument("prereg")
    e.set_defaults(func=_effects)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
