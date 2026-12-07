"""Shared locations. Large data lives outside git so every worktree sees the same files."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"  # result JSONs are committed

DATA_ROOT = Path(os.environ.get("AITRA_DATA", "D:/AiTraData"))
SYNTHETIC_DIR = DATA_ROOT / "synthetic"  # generated receipts and split instructions
EXTERNAL_DIR = DATA_ROOT / "external"  # MC-OCR, Viet-Receipt-VQA, Viet-Menu, ...
RELABELED_DIR = DATA_ROOT / "relabeled"  # hand-corrected external photos (train only)
REAL_DIR = DATA_ROOT / "real"  # HELD-OUT test set: read only by the eval script at gates
CHECKPOINTS_DIR = DATA_ROOT / "checkpoints"  # training checkpoints and adapters
