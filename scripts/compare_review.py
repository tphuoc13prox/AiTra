"""What Phuoc corrected in the label review, and the 2-of-15 stopping rule (ADR-0003, 2026-12-13e).

Compares the copy made before the review with the labels after it. Run after the review and before
the hash, from the repository root:

    PYTHONPATH=src python scripts/compare_review.py --who S5
    PYTHONPATH=src python scripts/compare_review.py --who S5 --out results/test-set/review-check.json

Prints counts and file stems only, never a name, a sentence, an amount or a person. A field counts as
corrected when it changes what is scored: item names are compared after ADR-0003 section 7
normalization, and splits in their canonical form. Groups come from ``results/test-set/review-draw.json``:
``mismatch``, ``flagged``, ``sample`` (15 bills) and ``ai_checked`` (not reviewed) are lists of stems.

Exit code: 0 = rule not triggered, 2 = not final (bills still to review or unreadable), 3 = triggered.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from aitra.eval.labels import LabelRecord, load_label
from aitra.eval.looklog import LOOK_LOG, is_real_path, log_look
from aitra.eval.metrics import ITEM_KEYS, NonCanonical, score_split
from aitra.paths import REAL_DIR, RESULTS_DIR
from aitra.schema import LineItem

REVIEWED = ("mismatch", "flagged", "sample")
SAMPLE_SIZE = 15
RULE_LIMIT = 2  # this many sampled bills with an error send every ai-checked bill to Phuoc
FIELDS = ("item_lines", "item_name", "quantity", "amount", "discount", "service_fee", "vat", "total", "split")


def _item_fields(before: list[LineItem], after: list[LineItem]) -> set[str]:
    """Scored item fields that differ. Lines equal under the strict key are set aside first."""
    key = ITEM_KEYS["strict"]
    kb, ka = Counter(map(key, before)), Counter(map(key, after))

    def rest(items, common):
        out = []
        for it in items:
            if common[key(it)] > 0:
                common[key(it)] -= 1
            else:
                out.append(key(it))
        return out

    left, right = rest(before, kb & ka), rest(after, kb & ka)
    out = {"item_lines"} if len(left) != len(right) else set()  # a line added or removed
    for b, a in zip(left, right):
        out |= {f for f, x, y in zip(("item_name", "quantity", "amount"), b, a) if x != y}
    return out


def corrected_fields(before: LabelRecord, after: LabelRecord) -> set[str]:
    """Names of the scored fields that the review changed."""
    b, a = before.receipt, after.receipt
    out: set[str] = set()
    if b is None or a is None:
        if (b is None) != (a is None):
            out.add("item_lines")
    else:
        out |= _item_fields(b.items, a.items)
        out |= {f for f in ("discount", "service_fee", "total") if getattr(b, f) != getattr(a, f)}
        if (b.vat, b.vat_included) != (a.vat, a.vat_included):
            out.add("vat")
    if before.split != after.split:
        same = False
        if before.split is not None and after.split is not None and a is not None:
            try:
                same = bool(score_split(before.split, after.split, [it.quantity for it in a.items])["exact"])
            except NonCanonical:
                pass
        if not same:
            out.add("split")
    return out


def compare(before_dir: Path, after_dir: Path, groups: dict[str, list[str]]) -> dict:
    """Counts and stems per group, plus the outcome of the stopping rule."""
    fields: dict[str, set[str]] = {}
    excluded, pending, unreadable, sentence_changed = set(), set(), set(), set()
    for stem in sorted({s for g in (*REVIEWED, "ai_checked") for s in groups[g]}):
        try:
            before, after = (load_label(Path(d) / f"{stem}.json") for d in (before_dir, after_dir))
        except (OSError, ValidationError):  # the error text could quote the label, so only the stem is kept
            unreadable.add(stem)
            continue
        if after.checked_by != "author":
            pending.add(stem)
        if after.exclude:
            if not before.exclude:
                excluded.add(stem)
            continue
        fields[stem] = corrected_fields(before, after)
        if "split" in fields[stem] and (before.sentence or "").strip() != (after.sentence or "").strip():
            sentence_changed.add(stem)

    def group(stems: list[str]) -> dict:
        hit = [s for s in stems if fields.get(s)]
        return {"bills": len(stems), "corrected": len(hit), "corrected_stems": {s: sorted(fields[s]) for s in hit},
                "fields": {f: n for f in FIELDS if (n := sum(f in fields[s] for s in hit))},
                "excluded": [s for s in stems if s in excluded],
                "not_reviewed": [s for s in stems if s in pending],
                "unreadable": [s for s in stems if s in unreadable],
                "split_and_sentence_changed": [s for s in hit if s in sentence_changed]}

    out = {g: group(sorted(groups[g])) for g in (*REVIEWED, "ai_checked")}
    reviewed = sorted({s for g in REVIEWED for s in groups[g]})
    sample = out["sample"]
    open_bills = [s for s in reviewed if s in pending or s in unreadable]
    triggered = sample["corrected"] >= RULE_LIMIT
    return {"groups": out, "review_list": len(reviewed), "corrected_total": sum(bool(fields.get(s)) for s in reviewed),
            "open": open_bills, "sample_errors": sample["corrected"], "sample_size": sample["bills"],
            "rule_limit": RULE_LIMIT,
            "rule": "triggered" if triggered else "not final" if open_bills else "not triggered"}


def load_groups(path: Path) -> dict[str, list[str]]:
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    groups = {g: list(rec[g]) for g in (*REVIEWED, "ai_checked")}
    if len(set(groups["sample"])) != SAMPLE_SIZE:
        raise SystemExit(f"{path}: the sample must hold {SAMPLE_SIZE} different bills, it has {len(set(groups['sample']))}")
    if clash := set(groups["ai_checked"]) & {s for g in REVIEWED for s in groups[g]}:
        raise SystemExit(f"{path}: both reviewed and ai_checked: {', '.join(sorted(clash))}")
    return groups


def print_report(r: dict) -> None:
    for name, g in r["groups"].items():
        title = "ai_checked (not on the review list)" if name == "ai_checked" else name
        print(f"{title}: {g['corrected']} of {g['bills']} bills corrected")
        if g["fields"]:
            print("  bills per field: " + ", ".join(f"{f} {n}" for f, n in g["fields"].items()))
        for s, f in g["corrected_stems"].items():
            print(f"  {s}: {', '.join(f)}")
        for key, text in (("excluded", "excluded in the review, not compared"),
                          ("split_and_sentence_changed", "split and sentence both changed (counted; a new sentence "
                                                         "is not by itself an error, so tell the coordinator)"),
                          ("not_reviewed", "not saved by Phuoc yet"), ("unreadable", "missing or unreadable")):
            if g[key] and not (name == "ai_checked" and key == "not_reviewed"):
                print(f"  {text}: {', '.join(g[key])}")
    print(f"review list: {r['corrected_total']} of {r['review_list']} bills corrected (a bill in two groups counts once)")
    print(f"STOPPING RULE: {r['sample_errors']} of {r['sample_size']} sampled bills had an error "
          f"(limit {r['rule_limit']}) -> {r['rule'].upper()}")
    if r["rule"] == "triggered":
        print("  every ai-checked bill goes to Phuoc for review before the hash")
    elif r["rule"] == "not final":
        print(f"  finish the review first: {len(r['open'])} bills are still open")


def main(argv: list[str] | None = None, look_log: Path = LOOK_LOG) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", type=Path, default=REAL_DIR / "labels_before_review")
    ap.add_argument("--after", type=Path, default=REAL_DIR / "labels")
    ap.add_argument("--groups", type=Path, default=RESULTS_DIR / "test-set" / "review-draw.json")
    ap.add_argument("--who", help="who runs it; required on the real set (goes into the look log)")
    ap.add_argument("--out", type=Path, help="also write the counts and stems as JSON")
    args = ap.parse_args(argv)
    groups = load_groups(args.groups)
    for d in (args.before, args.after):
        if not d.is_dir():
            raise SystemExit(f"{d} does not exist")
    if is_real_path(args.before) or is_real_path(args.after):
        if not args.who:
            raise SystemExit("real test set: --who is required (ADR-0003 section 5)")
        log_look(args.who, "compare:review labels before and after the review (counts and stems only)", "pre-hash",
                 result=args.out.as_posix() if args.out else "", log_path=look_log)
    report = compare(args.before, args.after, groups)
    print_report(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {"not triggered": 0, "not final": 2, "triggered": 3}[report["rule"]]


if __name__ == "__main__":
    sys.exit(main())
