"""The two model interfaces the app depends on, and how to pick an implementation.

- S1 (reader) provides ``read_receipt(image_path: Path) -> Receipt``.
- S3 (split parser) provides ``parse_split(sentence: str, items: list[LineItem]) -> SplitInstruction``.

The app finds them through environment variables holding ``package.module:function`` paths:

    AITRA_READER=aitra.reader.infer:read_receipt
    AITRA_PARSER=aitra.parser.infer:parse_split

Unset (or ``stub``) means the stubs in ``aitra.app.stubs``. Implementations may raise
``ReadError`` / ``ParseError`` with a message for the user (Vietnamese).
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from aitra.schema import LineItem, Receipt, SplitInstruction


class ReadError(Exception):
    """The receipt could not be read; the message is shown to the user."""


class ParseError(Exception):
    """The sentence could not be parsed; the message is shown to the user."""


class ReadReceipt(Protocol):
    def __call__(self, image_path: Path) -> Receipt: ...


class ParseSplit(Protocol):
    def __call__(self, sentence: str, items: list[LineItem]) -> SplitInstruction: ...


@dataclass(frozen=True)
class Engines:
    read_receipt: ReadReceipt
    parse_split: ParseSplit
    reader_name: str
    parser_name: str


def _load(spec: str) -> Callable:
    module, _, attr = spec.partition(":")
    if not module or not attr:
        raise ValueError(f"expected 'package.module:function', got {spec!r}")
    return getattr(importlib.import_module(module), attr)


def engines_from_env() -> Engines:
    from aitra.app import stubs

    reader_spec = os.environ.get("AITRA_READER", "stub")
    parser_spec = os.environ.get("AITRA_PARSER", "stub")
    return Engines(
        read_receipt=stubs.read_receipt if reader_spec == "stub" else _load(reader_spec),
        parse_split=stubs.parse_split if parser_spec == "stub" else _load(parser_spec),
        reader_name=reader_spec,
        parser_name=parser_spec,
    )
