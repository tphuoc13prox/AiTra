"""Look log for the held-out real test set (ADR-0003 section 5).

Every script that reads ``D:/AiTraData/real`` calls :func:`log_look` *before* reading.
"""

from __future__ import annotations

import csv
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from aitra.paths import REAL_DIR, REPO_ROOT, RESULTS_DIR

LOOK_LOG = RESULTS_DIR / "test-set-looks.csv"
COLUMNS = ["date_utc", "who", "what", "gate", "commit", "dirty", "manifest", "result"]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def is_real_path(path: Path | str, real_dir: Path = REAL_DIR) -> bool:
    """True if ``path`` is inside the held-out real test set folder."""
    try:
        Path(path).resolve().relative_to(Path(real_dir).resolve())
        return True
    except ValueError:
        return False


def read_looks(log_path: Path = LOOK_LOG) -> list[dict[str, str]]:
    if not Path(log_path).exists():
        return []
    with open(log_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def log_look(who: str, what: str, gate: str, manifest: str = "", result: str = "",
             log_path: Path = LOOK_LOG) -> dict[str, str]:
    """Append one row to the look log and return it. ``what`` should start with a short tag."""
    if not who.strip() or not what.strip() or not gate.strip():
        raise ValueError("who, what and gate are required for a look-log entry")
    row = {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "who": who,
        "what": what,
        "gate": gate,
        "commit": _git("rev-parse", "HEAD"),
        "dirty": str(bool(_git("status", "--porcelain"))).lower(),
        "manifest": str(manifest),
        "result": str(result),
    }
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def previous_runs(gate: str, tag: str, log_path: Path = LOOK_LOG) -> list[dict[str, str]]:
    """Rows of the same gate whose ``what`` starts with ``tag`` (e.g. ``eval:reader``)."""
    return [r for r in read_looks(log_path) if r["gate"] == gate and r["what"].startswith(tag)]
