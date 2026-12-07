"""Provenance block that every result JSON must carry (commit, dirty flag, seed, config hash)."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[2]
_PACKAGES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "pydantic")


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=_REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def config_hash(config: dict[str, Any]) -> str:
    """SHA-256 of the config serialized with sorted keys."""
    blob = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def provenance(config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Return the provenance dict to embed under the "provenance" key of a result JSON."""
    versions = {}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    gpu = None
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "seed": seed,
        "config_hash": config_hash(config),
        "config": config,
        "python": platform.python_version(),
        "packages": versions,
        "gpu": gpu,
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
