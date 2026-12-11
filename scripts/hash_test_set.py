"""Hash the held-out real test set into a committed manifest (ADR-0003 sections 2-3).

Run from the worktree root:

    PYTHONPATH=src python scripts/hash_test_set.py --batch A --check   # counts + problems, writes nothing
    PYTHONPATH=src python scripts/hash_test_set.py --batch A
    PYTHONPATH=src python scripts/hash_test_set.py --batch B --exclude-manifest results/test-set/manifest-A.json
    PYTHONPATH=src python scripts/hash_test_set.py --batch S --subdirs sentences   # Gate 3 sentences
    PYTHONPATH=src python scripts/hash_test_set.py --verify results/test-set/manifest-A.json
    PYTHONPATH=src python scripts/hash_test_set.py --verify results/test-set/manifest-A.json --write-ids ids.txt

Prints counts, file stems and row ids only. File contents are hashed, never shown.
``<root>/seen_by_claude.txt`` (optional, one file stem per line, ``#`` comments) lists photos a
Claude session has seen; the hash refuses while any of them is still scored (ADR-0003 1a).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aitra.eval.manifest import build_manifest, image_hashes, load_manifest, paths_in, verify_manifest
from aitra.paths import REAL_DIR, RESULTS_DIR

MANIFEST_DIR = RESULTS_DIR / "test-set"
SEEN_LIST = "seen_by_claude.txt"
SMALL_SET = 30
SMALL_SENTENCES = 100
E2E_TARGET = 20  # bills with a sentence and split; the 18 Dec e2e eval uses only these
DESCRIPTIVE_MIN_N = 10  # a source with fewer scored receipts is descriptive only (ADR-0003 1a)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REAL_DIR)
    ap.add_argument("--batch", help="batch name, e.g. A (13 Dec), B (late photos) or S (sentences)")
    ap.add_argument("--subdirs", nargs="+", default=["images", "labels"])
    ap.add_argument("--exclude-manifest", type=Path, action="append", default=[],
                    help="skip files already in these manifests (for a later batch)")
    ap.add_argument("--out", type=Path, help="default results/test-set/manifest-<batch>.json")
    ap.add_argument("--check", action="store_true", help="print counts and problems, write nothing")
    ap.add_argument("--force", action="store_true", help="overwrite an existing manifest (needs an ADR amendment)")
    ap.add_argument("--verify", type=Path, help="check an existing manifest against the files and exit")
    ap.add_argument("--write-ids", type=Path, help="with --verify: write the scored ids, one per line")
    args = ap.parse_args(argv)

    if args.verify:
        manifest = load_manifest(args.verify)
        problems = verify_manifest(manifest)
        if problems:
            print(f"FAILED: {len(problems)} problems")
            for p in problems[:20]:
                print("  " + p)
            return 1
        print(f"OK: every file matches the manifest (batch {manifest['batch']}, {len(manifest['ids'])} scored ids)")
        if args.write_ids:
            args.write_ids.parent.mkdir(parents=True, exist_ok=True)
            args.write_ids.write_text("".join(i + "\n" for i in manifest["ids"]), encoding="utf-8")
            print(f"wrote {len(manifest['ids'])} ids to {args.write_ids}")
        return 0

    if not args.batch:
        ap.error("--batch is required unless --verify is given")
    out = args.out or MANIFEST_DIR / f"manifest-{args.batch}.json"
    if out.exists() and not args.force and not args.check:
        print(f"{out} exists; a manifest is written once (use --force only with an ADR-0003 amendment)")
        return 1
    exclude: set[str] = set()
    known: set[str] = set()
    for m in args.exclude_manifest:
        earlier = load_manifest(m)
        exclude |= paths_in(earlier)
        known |= image_hashes(earlier)

    manifest = build_manifest(args.root, args.batch, tuple(args.subdirs), exclude, known,
                              read_seen_list(args.root / SEEN_LIST))
    blocking = blocking_problems(manifest, labels="labels" in args.subdirs)
    if "sentences" in args.subdirs:
        blocking += sentence_problems(args.root, manifest)
    if blocking:  # a manifest is written once, so fix these first
        print(f"batch {args.batch}: NOT written ({len(blocking)} problems to fix first)")
        for p in blocking:
            print("  " + p)
        _print_counts(manifest)
        return 2

    if args.check:
        print(f"batch {args.batch}: check OK, nothing written (no problems that block the hash)")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"batch {args.batch}: wrote {out}")
    _print_counts(manifest)
    for line in warnings(manifest, args.subdirs):
        print(line)
    return 0


def read_seen_list(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    entries = (line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8-sig").splitlines())
    return {Path(e).stem for e in entries if e}


def _ids(manifest: dict, key: str, limit: int = 20) -> str:
    ids = manifest.get("problem_ids", {}).get(key) or []
    more = f" … (+{len(ids) - limit})" if len(ids) > limit else ""
    return (": " + ", ".join(ids[:limit]) + more) if ids else ""


def blocking_problems(manifest: dict, labels: bool) -> list[str]:
    """Problems that must be fixed in the labeler or the folders before a manifest is written."""
    c, m = manifest["counts"], manifest
    out = []
    if c["duplicate_images"]:
        out.append(f"{c['duplicate_images']} images are byte-identical to another image (this or an earlier "
                   f"batch): keep one, move the others out of real/{_ids(m, 'duplicate_images')}")
    if not labels:
        return out
    if c["images_without_label"]:
        out.append(f"{c['images_without_label']} images have no label: label them, mark an unusable photo "
                   f"'exclude' in the labeler, or move it out of real/{_ids(m, 'images_without_label')}")
    if c["labels_without_image"]:
        out.append(f"{c['labels_without_image']} labels have no image: remove them or restore the image"
                   f"{_ids(m, 'labels_without_image')}")
    if c["unreadable_labels"]:
        out.append(f"{c['unreadable_labels']} label files are not valid JSON: open them in the labeler and save "
                   f"again: {', '.join(m['unreadable_labels'])}")
    if c["invalid_labels"]:
        out.append(f"{c['invalid_labels']} label files do not match the label format: open them in the labeler "
                   f"and save again: {', '.join(m['invalid_labels'])}")
    if c["scored_without_receipt"]:
        out.append(f"{c['scored_without_receipt']} scored labels have no receipt: finish them or mark them "
                   f"'exclude'{_ids(m, 'scored_without_receipt')}")
    if c["scored_source_missing"]:
        out.append(f"{c['scored_source_missing']} scored receipts have no source (own/web): set it in the labeler"
                   f"{_ids(m, 'scored_source_missing')}")
    if c["scored_seen_by_claude"]:
        out.append(f"{c['scored_seen_by_claude']} photos in {SEEN_LIST} are still scored: mark them 'exclude' "
                   f"with reason 'seen-by-claude' or move them out of real/{_ids(m, 'scored_seen_by_claude')}")
    return out


def warnings(manifest: dict, subdirs: list[str]) -> list[str]:
    c = manifest["counts"]
    out = []
    if "labels" in subdirs and c["scored"] < SMALL_SET:
        out.append(f"WARNING: only {c['scored']} scored receipts (< {SMALL_SET}): flag the small-test-set risk")
    if "labels" in subdirs:
        with_split = c["scored"] - c["scored_without_split"]
        out.append(f"E2E: {with_split} of {c['scored']} scored bills have a sentence and split; the end-to-end "
                   f"eval (18 Dec) uses only these (target >= {E2E_TARGET})")
        if c["scored_without_split"]:
            out.append(f"WARNING: {c['scored_without_split']} scored receipts have no sentence/split (not needed "
                       f"for Gate 2; left out of the e2e eval){_ids(manifest, 'scored_without_split')}")
        if with_split < E2E_TARGET:
            out.append(f"WARNING: only {with_split} bills with a sentence (< {E2E_TARGET}): add sentences in the "
                       "labeler before the hash if there is time")
    if "sentences" in subdirs and c["sentence_rows"] < SMALL_SENTENCES:
        out.append(f"WARNING: only {c['sentence_rows']} test sentences (< {SMALL_SENTENCES}): tell the coordinator")
    if "labels" in subdirs:
        for src in ("own", "web"):
            n = c[f"scored_{src}"]
            if 0 < n < DESCRIPTIVE_MIN_N:
                out.append(f"NOTE: only {n} scored '{src}' receipts (< {DESCRIPTIVE_MIN_N}): per-source '{src}' "
                           "numbers are descriptive only")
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
