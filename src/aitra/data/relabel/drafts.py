"""Relabeling drafts: open-weight reader → draft label files for S5's labeler (ADR-0004, D4).

    <images>/<stem>.jpg ──reader──▶ <drafts>/<stem>.json        label record, format aitra-label/1
                                    <drafts>/_raw/<stem>.json   reader output, errors, timing
                                    <drafts>/manifest.json      counts, reader, provenance

Phuoc then opens S5's labeler with ``--drafts <drafts> --receipt-only``; a draft pre-fills the form
and is never a final label. Drafts that do not validate still get a record (``receipt`` null and the
reason in ``notes``), so every image shows up in the labeler.

Guard rails: images and outputs must not be under the held-out ``REAL_DIR`` (ROADMAP rule 3).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from aitra.paths import REAL_DIR
from aitra.provenance import provenance
from aitra.schema import Receipt

from .readers import ReceiptReader, extract_json

LABEL_FORMAT = "aitra-label/1"  # tools/labeler (S5), aitra.eval.labels.LabelRecord
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def _inside(path: Path, root: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def guard_paths(*paths: Path, real_dir: Path = REAL_DIR) -> None:
    for p in paths:
        if _inside(p, real_dir):
            raise PermissionError(f"{p} is inside the held-out test set {real_dir}; drafts never touch it")


def arithmetic_warnings(r: Receipt) -> list[str]:
    """Same checks as the generator, as warnings: a printed receipt can itself be wrong."""
    from aitra.data.receipts.spec import arithmetic_errors

    return arithmetic_errors(r)


def draft_one(reader: ReceiptReader, image: Path) -> tuple[dict, dict]:
    """Run the reader on one image; return (label record, raw sidecar)."""
    started = time.perf_counter()
    raw, receipt, errors = None, None, []
    try:
        raw = reader.read(image)
        receipt = Receipt.model_validate(extract_json(raw))
    except ValidationError as e:
        errors = [f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]
    except Exception as e:  # reader crash or no JSON: keep going, Phuoc labels this one by hand
        errors = [f"{type(e).__name__}: {e}"]
    seconds = round(time.perf_counter() - started, 3)
    warnings = arithmetic_warnings(receipt) if receipt else []

    if receipt:
        note = f"Draft by {reader.name}; check every field."
        if warnings:
            note += " Arithmetic warnings: " + "; ".join(warnings)
    else:
        note = f"Draft by {reader.name} failed ({errors[0] if errors else 'unknown'}); label from scratch."
    record = {
        "label_format": LABEL_FORMAT,
        "image": image.name,
        "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "receipt": json.loads(receipt.model_dump_json()) if receipt else None,
        "notes": note,
        "labeler": None,
        "updated_utc": None,
    }
    sidecar = {
        "image": image.name,
        "reader": {"name": reader.name, "revision": getattr(reader, "revision", None)},
        "status": "valid" if receipt else "invalid",
        "errors": errors,
        "arithmetic_warnings": warnings,
        "seconds": seconds,
        "raw_output": raw if isinstance(raw, (str, dict)) else repr(raw),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return record, sidecar


def make_drafts(reader: ReceiptReader, images_dir: Path | str, drafts_dir: Path | str,
                overwrite: bool = False, limit: int | None = None) -> dict:
    images_dir, drafts_dir = Path(images_dir), Path(drafts_dir)
    guard_paths(images_dir, drafts_dir)
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if limit is not None:
        images = images[:limit]
    (drafts_dir / "_raw").mkdir(parents=True, exist_ok=True)

    counts: Counter = Counter()
    for image in images:
        out = drafts_dir / f"{image.stem}.json"
        if out.exists() and not overwrite:
            counts["skipped_existing"] += 1
            continue
        record, sidecar = draft_one(reader, image)
        out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        (drafts_dir / "_raw" / f"{image.stem}.json").write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
        counts[sidecar["status"]] += 1
        counts["with_arithmetic_warnings"] += bool(sidecar["arithmetic_warnings"])

    config = {
        "tool": "aitra.data.relabel drafts",
        "reader": {"name": reader.name, "revision": getattr(reader, "revision", None)},
        "images_dir": str(images_dir), "drafts_dir": str(drafts_dir),
        "overwrite": overwrite, "limit": limit,
    }
    manifest = {
        "images": len(images),
        "counts": dict(sorted(counts.items())),
        "provenance": provenance(config, seed=0),  # deterministic decoding; no sampling seed
    }
    (drafts_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
