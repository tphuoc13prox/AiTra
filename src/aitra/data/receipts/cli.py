"""CLI: python -m aitra.data.receipts {generate,check,sheet} ..."""

from __future__ import annotations

import argparse
import json
import sys

from aitra.paths import SYNTHETIC_DIR

from .catalog import DEFAULT_MENU_DIR
from .generate import DEFAULT_DEV_FRACTION, GENERATOR_VERSION, check_dir, generate
from .noise import NOISE_LEVELS


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m aitra.data.receipts", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="render synthetic receipts with exact Receipt labels")
    g.add_argument("--n", type=int, default=50)
    g.add_argument("--seed", type=int, default=1207)
    g.add_argument("--start", type=int, default=0, help="first sample index (for resuming or sharding)")
    g.add_argument("--out", default=str(SYNTHETIC_DIR / "receipts" / GENERATOR_VERSION))
    g.add_argument("--menu-dir", default=str(DEFAULT_MENU_DIR))
    g.add_argument("--noise", choices=NOISE_LEVELS, default="light",
                   help="v1 sets used 'mixed'; v2 sets use 'mixed_photo'")
    g.add_argument("--dev-fraction", type=float, default=DEFAULT_DEV_FRACTION)
    g.add_argument("--version", default=GENERATOR_VERSION,
                   help="generator version in sample seeds and ids (v1 reproduces the v1 set)")
    g.add_argument("--workers", type=int, default=1, help="processes; the output does not depend on it")

    c = sub.add_parser("check", help="validate labels and arithmetic of a generated directory")
    c.add_argument("dir")

    s = sub.add_parser("sheet", help="contact sheets of random samples into <dir>/review/")
    s.add_argument("dir")
    s.add_argument("--n", type=int, default=24)
    s.add_argument("--seed", type=int, default=0)

    args = p.parse_args(argv)
    if args.cmd == "sheet":
        from .sheet import contact_sheet

        for path in contact_sheet(args.dir, n=args.n, seed=args.seed):
            print(path)
        return 0
    if args.cmd == "generate":
        m = generate(args.out, args.n, args.seed, args.menu_dir, args.noise, args.start, args.dev_fraction,
                     version=args.version, workers=args.workers)
        print(json.dumps({"out": args.out, "count": m["count"], "splits": m["splits"], "counts": m["counts"]},
                         ensure_ascii=False, indent=2))
        problems = check_dir(args.out)
    else:
        problems = check_dir(args.dir)
    for line in problems:
        print(line, file=sys.stderr)
    print(f"{'OK' if not problems else 'FAILED'}: {len(problems)} problem(s)")
    return 1 if problems else 0
