"""SHA-256 manifests of the held-out test set (ADR-0003 sections 2-3).

Only counts and file names are ever printed; file contents are hashed, never shown.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from aitra.eval.labels import AI_CHECKED, AI_DRAFT, IMAGE_EXTS, SENTENCE_BY, SOURCES, LabelRecord, sentence_origin, sentence_writer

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
                   exclude: set[str] | None = None, known_sha256: set[str] | None = None,
                   seen_in_development: set[str] | None = None,
                   sentence_origins: dict[str, str] | None = None) -> dict:
    """Hash every file under ``root/<subdir>``, skipping relative paths in ``exclude``.

    Each image entry carries the ``source`` (own/friend/web) from its label (ADR-0003 1a). ``known_sha256``
    holds image hashes of earlier batches, so a re-downloaded duplicate is counted.
    ``seen_in_development`` holds stems a development session has seen; any of them still scored is listed
    in ``scored_seen_in_development`` (they are not eligible, ADR-0003 1a).
    ``sentence_origins`` (stem -> author/ai) is the fallback for labels without ``sentence_by``.
    Labels are validated against ``aitra-label/1``; nothing of their content is copied.
    """
    seen_in_development = seen_in_development or set()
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
    excluded, ids, unreadable, invalid, no_receipt, no_split = [], [], [], [], [], []
    sources: dict[str, str | None] = {}
    checked_by: dict[str, str | None] = {}
    sentence_by: dict[str, str | None] = {}  # bills with a sentence and split only
    for stem in sorted(image_stems & set(label_paths)):
        try:
            rec = json.loads(label_paths[stem].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            unreadable.append(stem)
            continue
        try:
            lab = LabelRecord.model_validate(rec)
        except ValidationError:
            invalid.append(stem)
            continue
        sources[stem] = lab.source if lab.source in SOURCES else None
        if lab.exclude:
            excluded.append(stem)
            continue
        ids.append(stem)
        if lab.receipt is None:
            no_receipt.append(stem)
        if lab.split is None or not lab.sentence:
            no_split.append(stem)
        else:
            sentence_by[stem] = sentence_origin(stem, lab, sentence_origins or {})
        checked_by[stem] = lab.checked_by
    for e in files:
        if e["path"].startswith("images/") and sources.get(Path(e["path"]).stem):
            e["source"] = sources[Path(e["path"]).stem]

    first: dict[str, str] = {h: "an earlier batch" for h in known_sha256}
    duplicate_stems = []  # identical image bytes, within this batch or against earlier batches
    for e in files:
        if e["path"].startswith("images/") and Path(e["path"]).suffix.lower() in IMAGE_EXTS:
            stem = Path(e["path"]).stem
            if e["sha256"] in first:
                duplicate_stems.append(f"{stem} (same as {first[e['sha256']]})")
            else:
                first[e["sha256"]] = stem
    duplicates = len(duplicate_stems)

    row_ids: list[str] = []  # Gate 3 TSV: ids of the data rows (header and blank lines skipped); nothing else is read
    for e in files:
        if e["path"].startswith("sentences/") and e["path"].lower().endswith(".tsv"):
            lines = (root / e["path"]).read_text(encoding="utf-8-sig").splitlines()
            row_ids += [line.split("\t", 1)[0].strip() for line in lines if line.strip()][1:]
    row_writers = {i: sentence_writer(i) for i in row_ids}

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
            "invalid_labels": len(invalid),
            "scored_without_receipt": len(no_receipt),
            "scored_without_split": len(no_split),
            "scored_author_checked": sum(v == "author" for v in checked_by.values()),
            "scored_ai_checked": sum(v == AI_CHECKED for v in checked_by.values()),
            "scored_ai_draft": sum(v == AI_DRAFT for v in checked_by.values()),
            "scored_labeler_missing": sum(v is None for v in checked_by.values()),
            **{f"scored_sentence_{who}": sum(v == who for v in sentence_by.values()) for who in SENTENCE_BY},
            "scored_sentence_by_missing": sum(v is None for v in sentence_by.values()),
            "scored_seen_in_development": sum(i in seen_in_development for i in ids),
            "sentence_rows": len(row_ids),
            **{f"sentence_rows_{who}": sum(row_writers[i] == who for i in row_ids) for who in SENTENCE_BY},
            "sentence_rows_unknown": sum(row_writers[i] is None for i in row_ids),
            **{f"scored_{src}": sum(sources[i] == src for i in ids) for src in SOURCES},
            "scored_source_missing": sum(sources[i] is None for i in ids),
            "duplicate_images": duplicates,
        },
        "ids": ids,
        "sources": {i: sources[i] for i in ids},  # source per scored id: no URLs, no names
        "checked_by": checked_by,  # author / ai-checked per scored id (ADR-0003, 2026-12-13e)
        "sentence_by": sentence_by,  # author/ai per scored id with a sentence and split
        "excluded": excluded,
        "unreadable_labels": unreadable,
        "invalid_labels": invalid,
        "problem_ids": {  # file stems only, so Phuoc knows which file to fix
            "images_without_label": sorted(image_stems - set(label_paths)),
            "labels_without_image": sorted(set(label_paths) - image_stems),
            "duplicate_images": duplicate_stems,
            "scored_source_missing": [i for i in ids if sources[i] is None],
            "scored_without_receipt": no_receipt,
            "scored_without_split": no_split,
            "scored_ai_draft": [i for i, v in checked_by.items() if v == AI_DRAFT],
            "scored_labeler_missing": [i for i, v in checked_by.items() if v is None],
            "scored_sentence_by_missing": [i for i, v in sentence_by.items() if v is None],
            "scored_seen_in_development": [i for i in ids if i in seen_in_development],
        },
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
