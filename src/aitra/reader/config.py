"""Frozen reader-ft settings (config.json next to this file) plus the hash of Phuoc's instruction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aitra.reader.prompt import INSTRUCTION, instruction_sha256

CONFIG_PATH = Path(__file__).with_name("config.json")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["instruction_sha256"] = instruction_sha256() if INSTRUCTION.strip() else None
    return cfg
