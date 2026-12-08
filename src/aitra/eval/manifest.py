"""SHA-256 manifests of the held-out test set (ADR-0003 sections 2-3).

Only counts and file names are ever printed; file contents are hashed, never shown.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from aitra.eval.labels import IMAGE_EXTS, SOURCES, VENUES

MANIFEST_FORMAT = "aitra-test-manifest/1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _list_digest(files: list[dict]) -> str:
    """Digest over (sha256, path[, source]) lines, so editing a file entry or its source is detected."""
    lines = "\n".join(f"{e['sha256']}  {e['path']}" + (f"  {e['source']}" if e.get("source") else "")
                      for e in sorted(files, key=lambda e: e["path"]))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def build_manifest(root: Path, batch: str, subdirs: tuple[str, ...] = ("images", "labels"),
                   exclude: set[str] | None = None, known_sha256: set[str] | None = None) -> dict:
    """Hash every file under ``root/<subdir>``, skipping relative paths in ``exclude``.

    Each image entry carries the ``source`` (own/web) from its label (ADR-0003 1a). ``known_sha256``
    holds image hashes of earlier batches, so a re-downloaded duplicate is counted.
    """
    root = Path(root)
    exclude = exclude or set()
    known_sha256 = known_sha256 or set()
    files = []
    for sub in subdirs:
        base = root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and rel not in exclude:
                files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})

    image_stems = {Path(e["path"]).stem for e in files
                   if e["path"].startswith("images/") and Path(e["path"]).suffix.lower() in IMAGE_EXTS}
    label_paths = {Path(e["path"]).stem: root / e["path"] for e in files
                   if e["path"].startswith("labels/") and e["path"].endswith(".json")}
    excluded, ids, unreadable = [], [], []
    sources: dict[str, str | None] = {}
    venues: dict[str, str | None] = {}
    for stem in sorted(image_stems & set(label_paths)):
        try:
            rec = json.loads(label_paths[stem].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            unreadable.append(stem)
            continue
        sources[stem] = rec.get("source") if rec.get("source") in SOURCES else None
        venues[stem] = rec.get("venue") if rec.get("venue") in VENUES else None
        (excluded if rec.get("exclude") else ids).append(stem)
    for e in files:
        if e["path"].startswith("images/") and sources.get(Path(e["path"]).stem):
            e["source"] = sources[Path(e["path"]).stem]

    seen_sha = set(known_sha256)
    duplicates = 0  # identical image bytes, within this batch or against earlier batches
    for e in files:
        if e["path"].startswith("images/") and Path(e["path"]).suffix.lower() in IMAGE_EXTS:
            duplicates += e["sha256"] in seen_sha
            seen_sha.add(e["sha256"])
    web = [i for i in ids if sources[i] == "web"]

    sentence_rows = 0  # Gate 3 TSV: data rows (header and blank lines not counted); content not read
    for e in files:
        if e["path"].startswith("sentences/") and e["path"].lower().endswith(".tsv"):
            lines = (root / e["path"]).read_text(encoding="utf-8-sig").splitlines()
            sentence_rows += max(0, sum(1 for line in lines if line.strip()) - 1)

    return {
        "manifest_format": MANIFEST_FORMAT,
        "batch": batch,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "root": root.as_posix(),
        "subdirs": list(subdirs),
        "counts": {
            "files": len(files),
            "images": len(image_stems),
            "labels": len(label_paths),
            "scored": len(ids),
            "excluded": len(excluded),
            "images_without_label": len(image_stems - set(label_paths)),
            "labels_without_image": len(set(label_paths) - image_stems),
            "unreadable_labels": len(unreadable),
            "sentence_rows": sentence_rows,
            "scored_own": sum(sources[i] == "own" for i in ids),
            "scored_web": len(web),
            "scored_source_missing": sum(sources[i] is None for i in ids),
            "scored_web_grocery": sum(venues[i] == "grocery" for i in web),
            "scored_web_venue_missing": sum(venues[i] is None for i in web),
            "duplicate_images": duplicates,
        },
        "ids": ids,
        "sources": {i: sources[i] for i in ids},  # source per scored id: no URLs, no names
        "venues": {i: venues[i] for i in ids},
        "excluded": excluded,
        "unreadable_labels": unreadable,
        "list_sha256": _list_digest(files),
        "files": files,
    }


def load_manifest(path: Path) -> dict:
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    if m.get("manifest_format") != MANIFEST_FORMAT:
        raise ValueError(f"{path} is not an {MANIFEST_FORMAT} manifest")
    return m


def image_hashes(manifest: dict) -> set[str]:
    return {e["sha256"] for e in manifest["files"]
            if e["path"].startswith("images/") and Path(e["path"]).suffix.lower() in IMAGE_EXTS}


def verify_manifest(manifest: dict, root: Path | None = None) -> list[str]:
    """Return a list of problems (missing or changed files); empty means the batch is intact."""
    root = Path(root or manifest["root"])
    problems = []
    if _list_digest(manifest["files"]) != manifest["list_sha256"]:
        problems.append("manifest file list was edited (list_sha256 mismatch)")
    for e in manifest["files"]:
        p = root / e["path"]
        if not p.is_file():
            problems.append(f"missing: {e['path']}")
        elif p.stat().st_size != e["bytes"] or sha256_file(p) != e["sha256"]:
            problems.append(f"changed: {e['path']}")
    return problems


def paths_in(manifest: dict) -> set[str]:
    return {e["path"] for e in manifest["files"]}
