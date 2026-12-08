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

from aitra.eval.manifest import build_manifest, image_hashes, load_manifest, paths_in, verify_manifest
from aitra.paths import REAL_DIR, RESULTS_DIR

MANIFEST_DIR = RESULTS_DIR / "test-set"
SMALL_SET = 30
SMALL_SENTENCES = 100
DESCRIPTIVE_MIN_N = 10  # a source with fewer scored receipts is descriptive only (ADR-0003 1a)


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
    known: set[str] = set()
    for m in args.exclude_manifest:
        earlier = load_manifest(m)
        exclude |= paths_in(earlier)
        known |= image_hashes(earlier)

    manifest = build_manifest(args.root, args.batch, tuple(args.subdirs), exclude, known)
    c = manifest["counts"]
    blocking = blocking_problems(c, labels="labels" in args.subdirs)
    if "sentences" in args.subdirs:
        blocking += sentence_problems(args.root, manifest)
    if blocking:  # a manifest is written once, so fix these first (ADR-0003 1a)
        print(f"batch {args.batch}: NOT written ({len(blocking)} problems to fix first)")
        for p in blocking:
            print("  " + p)
        _print_counts(manifest)
        return 2

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"batch {args.batch}: wrote {out}")
    _print_counts(manifest)
    if "labels" in args.subdirs and c["scored"] < SMALL_SET:
        print(f"WARNING: only {c['scored']} scored receipts (< {SMALL_SET}): flag the small-test-set risk")
    if "sentences" in args.subdirs and c["sentence_rows"] < SMALL_SENTENCES:
        print(f"WARNING: only {c['sentence_rows']} test sentences (< {SMALL_SENTENCES}): tell the coordinator")
    if "labels" in args.subdirs:
        for src in ("own", "web"):
            n = c[f"scored_{src}"]
            if 0 < n < DESCRIPTIVE_MIN_N:
                print(f"NOTE: only {n} scored '{src}' receipts (< {DESCRIPTIVE_MIN_N}): per-source '{src}' "
                      "numbers are descriptive only")
    return 0


def blocking_problems(c: dict, labels: bool) -> list[str]:
    """Problems that must be fixed in the labeler or the folders before a manifest is written."""
    out = []
    if c["duplicate_images"]:
        out.append(f"{c['duplicate_images']} images are byte-identical to another image (this or an earlier "
                   "batch): keep one, move the others out of real/")
    if labels and c["images_without_label"]:
        out.append(f"{c['images_without_label']} images have no label: label them, mark an unusable photo "
                   "'exclude' in the labeler, or move it out of real/")
    if labels and c["labels_without_image"]:
        out.append(f"{c['labels_without_image']} labels have no image: remove them or restore the image")
    if labels and c["unreadable_labels"]:
        out.append(f"{c['unreadable_labels']} label files are not valid JSON: open them in the labeler and save again")
    if labels and c["scored_source_missing"]:
        out.append(f"{c['scored_source_missing']} scored receipts have no source (own/web): set it in the labeler")
    return out


def sentence_problems(root: Path, manifest: dict) -> list[str]:
    """Gate 3 TSV rows that do not load or resolve on the official path (ADR-0003 section 7).

    Prints row ids and reasons only, never sentences, items or names.
    """
    try:
        import aitra.data.splits.labeled_tsv  # noqa: F401  (S3's loader, the official path)
        from aitra.eval.run import check_sentences_tsv
    except ImportError:
        return ["cannot check the sentences: aitra.data.splits.labeled_tsv (S3) is missing"]
    out = []
    for e in manifest["files"]:
        if e["path"].startswith("sentences/") and e["path"].lower().endswith(".tsv"):
            _, problems = check_sentences_tsv(Path(root) / e["path"])
            out += [f"{e['path']} row {rid}: {why}" for rid, why in problems]
    return out


def _print_counts(manifest: dict) -> None:
    for k, v in manifest["counts"].items():
        print(f"  {k:>24}: {v}")
    print(f"  {'list_sha256':>24}: {manifest['list_sha256']}")


if __name__ == "__main__":
    sys.exit(main())
