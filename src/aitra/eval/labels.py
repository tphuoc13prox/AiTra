"""Label file format written by tools/labeler (``aitra-label/1``) and loaders shared by the runner."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from aitra.schema import Receipt, SplitInstruction

LABEL_FORMAT = "aitra-label/1"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
SOURCES = ("own", "friend", "web")  # ADR-0003 1a: photos by Phuoc / by friends or family / public web
AI_DRAFT = "ai-draft"  # ``labeler`` of a drafted label Phuoc has not saved yet (ADR-0003, 2026-12-13d)
AI_CHECKED = "ai-checked"  # ``labeler`` of a label accepted on two matching AI readings, not seen by Phuoc (2026-12-13e)
SENTENCE_BY = ("author", "ai")  # who wrote the split sentence: Phuoc / an AI model
E2E_DRAW = "e2e-draw.json"  # in results/test-set/: the bills drawn for AI-drafted sentences


class LabelRecord(BaseModel):
    """One label file: ``<labels_dir>/<stem>.json`` for ``<images_dir>/<stem>.<ext>``."""

    label_format: str = LABEL_FORMAT
    image: str = Field(description="Image file name, relative to the images folder.")
    image_sha256: str | None = None
    receipt: Receipt | None = None
    sentence: str | None = None
    split: SplitInstruction | None = None
    sentence_by: Literal["author", "ai"] | None = Field(
        None, description="Who wrote the sentence: author = Phuoc; ai = drafted by an AI model, also when "
                          "Phuoc corrected it (ADR-0003, 2026-12-13d).")
    source: Literal["own", "friend", "web"] | None = Field(
        None, description="own = photographed by Phuoc; friend = by Phuoc's friends or family; "
                          "web = from a publicly visible web page (ADR-0003 1a).")
    source_url: str = Field("", description="Private: page URL. Stays in the label file under real/, "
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

    @property
    def checked_by(self) -> str | None:
        """``author`` (saved in the labeler by a person), ``ai-checked``, ``ai-draft``, or None if not stated."""
        who = (self.labeler or "").strip().casefold()
        return who if who in (AI_DRAFT, AI_CHECKED) else "author" if who else None

    @property
    def awaiting_review(self) -> bool:
        """Written by an AI model and not yet saved by Phuoc in the labeler."""
        return self.checked_by == AI_DRAFT


def read_sentence_origins(draw: Path) -> dict[str, str]:
    """stem -> "ai" (drawn for an AI draft) or "author" (had a sentence before the draw), from E2E_DRAW."""
    if not Path(draw).is_file():
        return {}
    d = json.loads(Path(draw).read_text(encoding="utf-8"))
    return {**{s: "author" for s in d["already_had_a_sentence"]}, **{e["stem"]: "ai" for e in d["drawn"]}}


def sentence_origin(stem: str, rec: LabelRecord, known: dict[str, str]) -> str | None:
    """Who wrote the label's sentence. Labels saved before ``sentence_by`` existed fall back to the
    ``ai-draft`` mark, then to the draw record (``known``); None = no sentence, or not known."""
    if not rec.sentence:
        return None
    return rec.sentence_by or ("ai" if rec.awaiting_review else known.get(stem))


def sentence_writer(row_id: str) -> str | None:
    """Gate 3 rows: ``t012`` = drafted by an AI model ("ai"), ``p012`` = written by Phuoc ("author");
    None for any other id (ADR-0003, 2026-12-13f)."""
    m = re.match(r"([tp])[-_]?\d", row_id.strip(), re.IGNORECASE)
    return {"t": "ai", "p": "author"}[m.group(1).lower()] if m else None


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
