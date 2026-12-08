"""Frozen reader-ft settings (config.json next to this file) plus the hash of Phuoc's instruction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from aitra.reader.prompt import INSTRUCTION_PATH

CONFIG_PATH = Path(__file__).with_name("config.json")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["instruction_sha256"] = (
        hashlib.sha256(INSTRUCTION_PATH.read_bytes()).hexdigest() if INSTRUCTION_PATH.exists() else None
    )
    return cfg
