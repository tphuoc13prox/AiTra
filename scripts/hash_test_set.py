"""Hash the held-out real test set into a committed manifest (ADR-0003 sections 2-3).

Run from the worktree root:

    PYTHONPATH=src python scripts/hash_test_set.py --batch A
    PYTHONPATH=src python scripts/hash_test_set.py --batch B --exclude-manifest results/test-set/manifest-A.json
    PYTHONPATH=src python scripts/hash_test_set.py --batch S --subdirs sentences   # Gate 3 sentences
    PYTHONPATH=src python scripts/hash_test_set.py --verify results/test-set/manifest-A.json

Prints counts only. File contents are hashed, never shown.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aitra.eval.manifest import build_manifest, load_manifest, paths_in, verify_manifest
from aitra.paths import REAL_DIR, RESULTS_DIR

MANIFEST_DIR = RESULTS_DIR / "test-set"
SMALL_SET = 30
SMALL_SENTENCES = 100


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REAL_DIR)
    ap.add_argument("--batch", help="batch name, e.g. A (13 Dec) or B (late photos)")
    ap.add_argument("--subdirs", nargs="+", default=["images", "labels"])
    ap.add_argument("--exclude-manifest", type=Path, action="append", default=[],
                    help="skip files already in these manifests (for a later batch)")
    ap.add_argument("--out", type=Path, help="default results/test-set/manifest-<batch>.json")
    ap.add_argument("--force", action="store_true", help="overwrite an existing manifest (needs an ADR amendment)")
    ap.add_argument("--verify", type=Path, help="check an existing manifest against the files and exit")
    args = ap.parse_args(argv)

    if args.verify:
        problems = verify_manifest(load_manifest(args.verify))
        if problems:
            print(f"FAILED: {len(problems)} problems")
            for p in problems[:20]:
                print("  " + p)
            return 1
        print("OK: every file matches the manifest")
        return 0

    if not args.batch:
        ap.error("--batch is required unless --verify is given")
    out = args.out or MANIFEST_DIR / f"manifest-{args.batch}.json"
    if out.exists() and not args.force:
        print(f"{out} exists; a manifest is written once (use --force only with an ADR-0003 amendment)")
        return 1
    exclude: set[str] = set()
    for m in args.exclude_manifest:
        exclude |= paths_in(load_manifest(m))

    manifest = build_manifest(args.root, args.batch, tuple(args.subdirs), exclude)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    c = manifest["counts"]
    print(f"batch {args.batch}: wrote {out}")
    for k, v in c.items():
        print(f"  {k:>22}: {v}")
    print(f"  {'list_sha256':>22}: {manifest['list_sha256']}")
    if "labels" in args.subdirs and c["scored"] < SMALL_SET:
        print(f"WARNING: only {c['scored']} scored receipts (< {SMALL_SET}): flag the small-test-set risk")
    if "sentences" in args.subdirs and c["sentence_rows"] < SMALL_SENTENCES:
        print(f"WARNING: only {c['sentence_rows']} test sentences (< {SMALL_SENTENCES}): tell the coordinator")
    if c["images_without_label"] or c["labels_without_image"] or c["unreadable_labels"]:
        print("WARNING: some images/labels are unpaired or unreadable; fix before committing the manifest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
