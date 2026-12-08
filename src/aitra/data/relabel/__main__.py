"""CLI: python -m aitra.data.relabel drafts [--images DIR] [--out DIR] [--reader SPEC] ...

Examples:
    # until S1's reader exists: empty drafts, Phuoc labels from scratch
    python -m aitra.data.relabel drafts --reader stub-empty
    # pipeline test on synthetic review images (never on real photos)
    python -m aitra.data.relabel drafts --images D:/AiTraData/synthetic/receipts/review/images \\
        --out <scratch>/drafts --reader synthetic-oracle \\
        --reader-option labels_dir=D:/AiTraData/synthetic/receipts/review/labels
    # S1's zero-shot reader (needs a GPU slot in the ROADMAP calendar)
    python -m aitra.data.relabel drafts --reader aitra.reader.zero_shot:make_reader
"""

from __future__ import annotations

import argparse
import json
import sys

from aitra.paths import RELABELED_DIR

from .drafts import make_drafts
from .readers import load_reader


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m aitra.data.relabel", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("drafts", help="run a reader on photos and write draft labels for the labeler")
    d.add_argument("--images", default=str(RELABELED_DIR / "images"))
    d.add_argument("--out", default=str(RELABELED_DIR / "drafts"))
    d.add_argument("--reader", default="stub-empty")
    d.add_argument("--reader-option", action="append", default=[], metavar="KEY=VALUE",
                   help="keyword argument for the reader factory (repeatable)")
    d.add_argument("--overwrite", action="store_true", help="redo drafts that already exist")
    d.add_argument("--limit", type=int)
    args = p.parse_args(argv)

    options = dict(kv.split("=", 1) for kv in args.reader_option)
    reader = load_reader(args.reader, options)
    m = make_drafts(reader, args.images, args.out, overwrite=args.overwrite, limit=args.limit)
    print(json.dumps({"out": args.out, "reader": reader.name, "images": m["images"], "counts": m["counts"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
