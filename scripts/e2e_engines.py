"""Which engine answered each end-to-end bill, as counts only (after scoring; ADR-0003 2026-12-15c).

    python scripts/e2e_engines.py D:/AiTraData/real/predictions/e2e/e2e.jsonl

Reads only the ``engines`` field of each line (and, for a failed bill, its ``error`` stage). Prints counts:
never an id, a sentence, a name, an amount or a message. Log the look first (python -m aitra.eval.looklog).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def count(path: Path) -> dict[str, Counter]:
    reader, parser, pair, failed = Counter(), Counter(), Counter(), Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        eng = rec.get("engines")
        if isinstance(eng, dict):
            r, p = str(eng.get("reader")), str(eng.get("parser"))
            reader[r] += 1
            parser[p] += 1
            pair[f"{r}+{p}"] += 1
        else:
            failed[str(rec.get("error"))] += 1
    return {"reader": reader, "parser": parser, "reader+parser": pair, "failed at": failed}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__)
        return 2
    counts = count(Path(args[0]))
    print(f"bills: {sum(counts['reader'].values()) + sum(counts['failed at'].values())}")
    for k, c in counts.items():
        print(f"{k}: " + (", ".join(f"{n} {v}" for n, v in sorted(c.items())) or "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
