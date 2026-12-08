"""CLI: python -m aitra.data.receipts {generate,check} ..."""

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
    g.add_argument("--noise", choices=NOISE_LEVELS, default="light")
    g.add_argument("--dev-fraction", type=float, default=DEFAULT_DEV_FRACTION)

    c = sub.add_parser("check", help="validate labels and arithmetic of a generated directory")
    c.add_argument("dir")

    args = p.parse_args(argv)
    if args.cmd == "generate":
        m = generate(args.out, args.n, args.seed, args.menu_dir, args.noise, args.start, args.dev_fraction)
        print(json.dumps({"out": args.out, "count": m["count"], "splits": m["splits"], "counts": m["counts"]},
                         ensure_ascii=False, indent=2))
        problems = check_dir(args.out)
    else:
        problems = check_dir(args.dir)
    for line in problems:
        print(line, file=sys.stderr)
    print(f"{'OK' if not problems else 'FAILED'}: {len(problems)} problem(s)")
    return 1 if problems else 0
