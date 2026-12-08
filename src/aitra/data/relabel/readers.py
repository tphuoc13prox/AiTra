"""Reader interface for relabeling drafts (ADR-0004, D4) and the stub readers used until S1's is ready.

A reader is any object with:
    name: str                      e.g. "vintern-1b-v3_5-zero-shot"
    revision: str | None           model revision / commit, recorded in every draft
    read(image: Path) -> str | dict    raw model output: JSON text (possibly with prose or ``` fences)
                                       or an already-parsed dict

S1's reader plugs in as ``--reader some.module:factory`` where ``factory(**options)`` returns such an
object. Nothing here imports a model.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class ReceiptReader(Protocol):
    name: str
    revision: str | None

    def read(self, image: Path) -> str | dict: ...


class EmptyReader:
    """Returns nothing usable: every draft is empty and Phuoc labels from scratch."""

    name = "stub-empty"
    revision = None

    def read(self, image: Path) -> str:
        return "{}"


class SyntheticOracleReader:
    """Test-only reader: returns the generator's own label for a synthetic image.

    Exercises the whole draft path (parsing, validation, arithmetic warnings, labeler file format)
    without a model. It only works on images that have a label with the same stem in ``labels_dir``.
    """

    revision = None

    def __init__(self, labels_dir: str | Path, prose: bool = False):
        self.labels_dir = Path(labels_dir)
        self.prose = prose  # wrap the JSON like a chatty VLM would, to test extraction
        self.name = f"stub-synthetic-oracle({self.labels_dir.name})"

    def read(self, image: Path) -> str:
        text = (self.labels_dir / f"{Path(image).stem}.json").read_text(encoding="utf-8")
        return f"Here is the receipt:\n```json\n{text}\n```\n" if self.prose else text


def load_reader(spec: str, options: dict | None = None) -> ReceiptReader:
    """``stub-empty``, ``synthetic-oracle`` (needs options['labels_dir']) or ``module:factory``."""
    options = options or {}
    if spec == "stub-empty":
        return EmptyReader()
    if spec == "synthetic-oracle":
        return SyntheticOracleReader(**options)
    if ":" not in spec:
        raise ValueError(f"unknown reader {spec!r}: use stub-empty, synthetic-oracle or module:factory")
    module, attr = spec.split(":", 1)
    reader = getattr(importlib.import_module(module), attr)(**options)
    if not isinstance(reader, ReceiptReader):
        raise TypeError(f"{spec} did not return an object with name, revision and read()")
    return reader


def extract_json(raw: str | dict) -> dict:
    """The first JSON object in a model's output (``` fences and surrounding prose are ignored)."""
    if isinstance(raw, dict):
        return raw
    decoder = json.JSONDecoder()
    for i, ch in enumerate(raw):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(raw, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError("no JSON object in the reader output")
