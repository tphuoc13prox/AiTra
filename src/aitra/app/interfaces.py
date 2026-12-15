"""The two engine interfaces the app depends on, and how to pick implementations.

- Reader: ``read_receipt(image_path: Path) -> Receipt``
- Split parser: ``parse_split(sentence: str, items: list[LineItem]) -> SplitInstruction``

Each is chosen by an environment variable holding a comma-separated chain, primary first; an
entry is an alias or a ``package.module:function`` path:

    AITRA_READER=vlm,ocr        # fine-tuned VLM, OCR+regex if it fails      (default: stub)
    AITRA_PARSER=llm            # fine-tuned parser; rules are always the last fallback (default: rules)
    AITRA_GPU_BUDGET_GIB=4.5    # planned GPU memory for loaded models (see aitra.app.models)

Aliases: readers ``stub``, ``ocr``, ``vlm``; parsers ``stub``, ``rules``, ``llm``.
Implementations may raise ``ReadError`` / ``ParseError`` with a message for the user (Vietnamese).
Any other exception, or a result that is not a valid Receipt / SplitInstruction, makes the app
try the next engine in the chain (``aitra.app.pipeline``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from aitra.app.models import DEFAULT_GPU_BUDGET_GIB, Engine, ModelManager
from aitra.hf_cache import find_snapshot
from aitra.schema import LineItem, Receipt, SplitInstruction


class ReadError(Exception):
    """The receipt could not be read; the message is shown to the user."""


class ParseError(Exception):
    """The sentence could not be parsed; the message is shown to the user."""


class ReadReceipt(Protocol):
    def __call__(self, image_path: Path) -> Receipt: ...


class ParseSplit(Protocol):
    def __call__(self, sentence: str, items: list[LineItem]) -> SplitInstruction: ...


READER_ALIASES = {
    "stub": "aitra.app.stubs:read_receipt",
    "ocr": "aitra.app.engines:ocr_regex_reader",  # S1's OCR+regex baseline (aitra.reader.ocr_regex)
    "vlm": "aitra.reader.infer:read_receipt",  # S1's fine-tuned Qwen2-VL reader
}
PARSER_ALIASES = {
    "stub": "aitra.app.stubs:parse_split",
    "rules": "aitra.app.engines:rules_parser",  # keyword rules (aitra.parser.rules_v3)
    "llm": "aitra.parser.infer:parse_split",  # S3's fine-tuned Qwen3-1.7B parser
}
FALLBACK_PARSER = "rules"


@dataclass
class Engines:
    readers: list[Engine]
    parsers: list[Engine]
    models: ModelManager = field(default_factory=ModelManager)

    @classmethod
    def of(cls, read_receipt: ReadReceipt, parse_split: ParseSplit,
           reader_name: str = "reader", parser_name: str = "parser") -> "Engines":
        """One reader and one parser given as plain functions (tests, scripts)."""
        return cls([Engine(reader_name, fn=read_receipt)], [Engine(parser_name, fn=parse_split)])

    def find_bases(self) -> list[tuple[str, Path]]:
        """(engine, snapshot folder) of every configured model engine's base model. Raises
        ``BaseModelNotFound`` with all places searched. Loads nothing."""
        return [(e.name, find_snapshot(**e.base)[1]) for e in (*self.readers, *self.parsers) if e.base]

    def start_loading(self):
        """Load the first model of each chain in the background (nothing with stubs, rules or OCR)."""
        firsts = [next((e for e in chain if e.is_model), None) for chain in (self.readers, self.parsers)]
        return self.models.start_loading([e for e in firsts if e])

    @property
    def reader_name(self) -> str:
        return self.readers[0].name

    @property
    def parser_name(self) -> str:
        return self.parsers[0].name


def _chain(value: str, aliases: dict[str, str], always_last: str | None = None) -> list[Engine]:
    names = [v.strip() for v in value.split(",") if v.strip()]
    if not names:
        raise ValueError("empty engine list")
    if always_last and always_last not in names and aliases[always_last] not in names:
        names.append(always_last)
    return [Engine(n, spec=aliases.get(n, n)) for n in dict.fromkeys(names)]


def engines_from_env() -> Engines:
    readers = _chain(os.environ.get("AITRA_READER", "stub"), READER_ALIASES)
    parsers = _chain(os.environ.get("AITRA_PARSER", FALLBACK_PARSER), PARSER_ALIASES, always_last=FALLBACK_PARSER)
    budget = float(os.environ.get("AITRA_GPU_BUDGET_GIB", DEFAULT_GPU_BUDGET_GIB))
    return Engines(readers, parsers, ModelManager(budget))
