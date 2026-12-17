"""Training pairs for FT-3 (parser-ft-plan.md, Amendment 2026-12-15 "14j"). Builds files; trains nothing.

    PYTHONPATH=src python -m aitra.data.splits.ft3_data            # v1-clean/ft3/: FT-2's final file + restored pairs
    PYTHONPATH=src python -m aitra.data.splits.ft3_data --draw     # the audit sample, drawn after 14j is committed

Only pairs the filter of 2026-12-14b dropped for one reason are restored, and no sentence is written:
- s09 templates dropped only because "X bao <dish>" was stored as X's own dish. Their answer is rewritten in the one
  convention of ADR-0002 ("X bao" is a treat): X pays for the dish, and a dish nobody is named for goes to the people
  who share the rest. A pair is restored only if every person's amount stays the same.
- s38 templates dropped only for their seed line ("chia cho A, B, C khỏi B" stores B as excluded).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from aitra.calc import exact_shares
from aitra.data.splits.clean import BAD_PATTERNS, CLEAN_DIR
from aitra.eval.manifest import sha256_file
from aitra.parser.ft_data import SPLITS_DIR
from aitra.provenance import provenance
from aitra.schema import LineItem, Receipt, SplitInstruction

FT2_FINAL, OUT = CLEAN_DIR / "ft2-final", CLEAN_DIR / "ft3"
BAO_LINES = ("s09", "s11")  # s11 has dev_unseen pairs only: its answers are converted for scoring, never trained on
RESTORE = {"s09": "restored_bao", "s38": "restored_khoi"}
AUDIT = {"restored_bao": 10, "restored_khoi": 10}
AUDIT_PASS, AUDIT_SEED = 9, 20261218  # per part


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def amounts(truth: dict, n_items: int, quantities=None) -> dict[str, object]:
    """Exact amount per person on a made-up receipt whose prices differ enough to tell items apart."""
    qs = quantities or [1] * n_items
    items = [LineItem(name=f"m{i}", quantity=q, amount=1000 * (2 ** i) + 7 * i) for i, q in enumerate(qs)]
    return exact_shares(Receipt(items=items, total=sum(i.amount for i in items)), SplitInstruction.model_validate(truth))


def bao_to_treat(rec: dict) -> dict | None:
    """The answer with every "X bao <dish>" stored as a treat of X; None when nothing changes or an amount would."""
    t = rec["truth"]
    owners = {p for p in t["people"] if re.search(rf"(?<!\w){re.escape(p)} bao(?!\w)", rec["sentence"])}
    mine = {p: sorted(a["item"] for a in t["assignments"] if a["people"] == [p] and not a["units"] and not a["weights"])
            for p in owners}
    mine = {p: items for p, items in mine.items() if items}
    if not mine:
        return None
    moved = {i for items in mine.values() for i in items}
    new = {**t, "assignments": [a for a in t["assignments"] if a["item"] not in moved],
           "treats": [*t["treats"], *({"payer": p, "covers": None, "items": items} for p, items in sorted(mine.items()))]}
    if amounts(new, len(rec["items"]), rec.get("quantities")) != amounts(t, len(rec["items"]), rec.get("quantities")):
        return None
    return {**rec, "truth": new}


def restorable(rec: dict, why: list[str]) -> str | None:
    """The part a dropped template goes back to, or None."""
    line = rec["seed_ids"][0]
    if rec["source"] != "template" or line not in RESTORE or why != [BAD_PATTERNS[line]]:
        return None
    return RESTORE[line]


def build(v1: list[dict], why: dict[str, list[str]]) -> tuple[dict[str, list[dict]], Counter]:
    parts, lost = {p: [] for p in AUDIT}, Counter()
    for rec in v1:
        part = restorable(rec, why.get(rec["id"], []))
        if part is None:
            continue
        if part == "restored_bao":
            new = bao_to_treat(rec)
            if new is None:
                lost["s09: no 'X bao' dish found, or an amount would change"] += 1
                continue
            rec = new
        parts[part].append({**rec, "part": part})
    return parts, lost


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--draw", action="store_true", help="draw the audit sample of the restored pairs")
    args = ap.parse_args(argv)
    train = args.out / "pairs_train.jsonl"
    if args.draw:
        rows = [r for r in _read(train) if r["part"] in AUDIT]
        rng, sample = random.Random(AUDIT_SEED), []
        for part, n in AUDIT.items():
            sample += [{"id": r["id"], "source": part, "patterns": r["seed_ids"]}
                       for r in rng.sample(sorted((r for r in rows if r["part"] == part), key=lambda r: r["id"]), n)]
        rng.shuffle(sample)
        doc = {"audit": "FT-3 restored", "pass_min": AUDIT_PASS * len(AUDIT), "pass_min_per_part": AUDIT_PASS,
               "pairs_sha256": sha256_file(train), "seed": AUDIT_SEED, "n": len(sample), "by_source": AUDIT, "sample": sample}
        (args.out / "audit-ft3-sample.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(sample)} pairs drawn: {dict(Counter(s['source'] for s in sample))}")
        return
    why = {r["id"]: r["why"] for r in _read(CLEAN_DIR / "dropped.jsonl")}
    parts, lost = build(_read(SPLITS_DIR / "pairs_train.jsonl"), why)
    ft2 = _read(FT2_FINAL / "pairs_train.jsonl")
    rows = ft2 + [r for p in AUDIT for r in parts[p]]
    assert len({r["id"] for r in rows}) == len(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    summary = {"n": len(rows), "ft2_pairs": len(ft2), "ft2_sha256": sha256_file(FT2_FINAL / "pairs_train.jsonl"),
               "restored": {p: len(v) for p, v in parts.items()}, "not_restored": dict(lost),
               "restored_by_line": dict(Counter(r["seed_ids"][0] for p in AUDIT for r in parts[p])),
               "sha256": sha256_file(train), "provenance": provenance({"restore": RESTORE}, AUDIT_SEED)}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "provenance"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
