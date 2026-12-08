"""Label file format written by tools/labeler (``aitra-label/1``) and loaders shared by the runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from aitra.schema import Receipt, SplitInstruction

LABEL_FORMAT = "aitra-label/1"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
SOURCES = ("own", "web")  # ADR-0003 amendment 2026-12-08: Phuoc's photos / Pinterest
VENUES = ("eatery", "grocery")


class LabelRecord(BaseModel):
    """One label file: ``<labels_dir>/<stem>.json`` for ``<images_dir>/<stem>.<ext>``."""

    label_format: str = LABEL_FORMAT
    image: str = Field(description="Image file name, relative to the images folder.")
    image_sha256: str | None = None
    receipt: Receipt | None = None
    sentence: str | None = None
    split: SplitInstruction | None = None
    source: Literal["own", "web"] | None = Field(
        None, description="own = photographed by Phuoc; web = downloaded from Pinterest (ADR-0003 1a).")
    venue: Literal["eatery", "grocery"] | None = Field(
        None, description="eatery = restaurant/cafe/quan; grocery = grocery or convenience store.")
    source_url: str = Field("", description="Private: pin URL. Stays in the label file under real/, "
                                            "never copied into manifests or results.")
    exclude: bool = False
    exclude_reason: str | None = None
    notes: str = ""
    labeler: str | None = None
    updated_utc: str | None = None

    @property
    def complete(self) -> bool:
        """Receipt, sentence and split are all present."""
        return self.receipt is not None and bool(self.sentence) and self.split is not None


def load_label(path: Path) -> LabelRecord:
    return LabelRecord.model_validate_json(Path(path).read_text(encoding="utf-8"))


def load_labels(labels_dir: Path, ids: list[str] | None = None) -> dict[str, LabelRecord]:
    """Load ``<stem>.json`` label files; ``ids`` restricts to those stems (e.g. a manifest batch)."""
    labels_dir = Path(labels_dir)
    paths = sorted(labels_dir.glob("*.json")) if ids is None else [labels_dir / f"{i}.json" for i in ids]
    return {p.stem: load_label(p) for p in paths}


def read_records(path: Path) -> dict[str, Any]:
    """Read id -> raw object from a folder of ``<id>.json`` files or a ``.jsonl`` file.

    JSONL lines are ``{"id": ..., ...}``; the whole line is the record. Unparseable files are kept
    as ``{"_raw": text}`` so the caller can count them as parse failures.
    """
    path = Path(path)
    out: dict[str, Any] = {}
    if path.is_dir():
        for p in sorted(path.glob("*.json")):
            text = p.read_text(encoding="utf-8")
            try:
                out[p.stem] = json.loads(text)
            except json.JSONDecodeError:
                out[p.stem] = {"_raw": text}
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[str(rec["id"])] = rec
    return out
