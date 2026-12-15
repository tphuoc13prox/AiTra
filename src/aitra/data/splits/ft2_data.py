"""Training pairs proposed for FT-2 (parser-ft-plan.md, Amendment 2026-12-14c). Builds files; trains nothing.

    PYTHONPATH=src python -m aitra.data.splits.ft2_data      # writes v1-clean/ft2/ and the extra audit sample

Cleaned train pairs plus three kinds made by code from them. No new sentence is written: names are replaced,
words are deleted, or a rest phrase is replaced by printed item names.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from aitra.data.splits.clean import CLEAN_DIR, reasons
from aitra.data.splits.probe_sets import SEED, make_shared, make_speaker, read_pairs
from aitra.eval.manifest import sha256_file
from aitra.parser.ft_data import SPLITS_DIR
from aitra.provenance import provenance

N_SPEAKER = 1400
AUDIT_EXTRA = {"speaker": 8, "shared": 8, "repaired": 4}
EXTRA_PASS = 18
_SEP = r"(?: ?& ?| và | va |, )"


def repair_s35(rec: dict) -> dict | None:
    """'A không ăn X, còn lại A & B & C đều share X' without the second A; None when fewer than two sharers stay."""
    head = re.match(r"(.+?) (?:không ăn|khong an)(?!\w)", rec["sentence"])
    cut = re.search(r"(?<!\w)(?:còn lại|con lai) ", rec["sentence"])
    if rec["source"] != "template" or rec["seed_ids"][0] != "s35" or not head or not cut:
        return None
    person, sharers = head[1], rec["truth"]["assignments"][0]["people"]
    if person not in rec["truth"]["people"] or person in sharers or len(sharers) < 2:
        return None
    start, tail = rec["sentence"][:cut.end()], rec["sentence"][cut.end():]
    listed, share, rest = re.split(r"( (?:đều|deu) share(?!\w))", tail, maxsplit=1)
    name = rf"(?<!\w){re.escape(person)}(?!\w)"
    listed, n = re.subn(rf"^{name}{_SEP}|{_SEP}{name}(?={_SEP}|$)", "", listed, count=1)
    if n != 1 or sorted(re.split(_SEP, listed)) != sorted(sharers):
        return None
    return {**rec, "id": f"{rec['id']}#fixed", "base_id": rec["id"], "sentence": start + listed + share + rest}


def build(clean: list[dict], v1: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    shared = [r for r in make_shared(clean, seed)[0] if r["variant"] != "control"]
    fixed = [r for r in map(repair_s35, v1) if r]
    # the other rules of the filter still apply to a repaired pair
    fixed = [r for r in fixed if not reasons({**r, "seed_ids": ["-", *r["seed_ids"][1:]]}, r["sentence"])]
    speaker = make_speaker(clean + shared + fixed, seed)[0]
    speaker = random.Random(seed).sample(sorted(speaker, key=lambda r: r["id"]), min(N_SPEAKER, len(speaker)))
    return {"cleaned": clean, "shared": shared, "repaired": fixed, "speaker": speaker}


def _kind(base_id: str) -> str:
    return {"named": "shared", "bare": "shared", "fixed": "repaired"}.get(base_id.partition("#")[2], "cleaned")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=CLEAN_DIR / "ft2")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    parts = build(read_pairs("train", CLEAN_DIR), read_pairs("train", SPLITS_DIR))
    rows = [{**r, "part": part} for part, recs in parts.items() for r in recs]
    assert len({r["id"] for r in rows}) == len(rows)
    train = args.out / "pairs_train.jsonl"
    train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    rng, sample = random.Random(SEED + 2), []
    for part, n in AUDIT_EXTRA.items():
        sample += [{"id": r["id"], "source": part, "patterns": r["seed_ids"]}
                   for r in rng.sample(sorted(parts[part], key=lambda r: r["id"]), n)]
    rng.shuffle(sample)
    doc = {"audit": "D2b-extra", "pass_min": EXTRA_PASS, "pairs_sha256": sha256_file(train), "seed": SEED + 2,
           "n": len(sample), "by_source": AUDIT_EXTRA, "sample": sample}
    (args.out / "audit-extra-sample.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {"n": len(rows), "parts": {k: len(v) for k, v in parts.items()},
               "speaker_from": dict(Counter(_kind(r["base_id"]) for r in parts["speaker"])),
               "families": dict(Counter(f for r in rows for f in set(r["families"]))), "sha256": sha256_file(train),
               "provenance": provenance({"n_speaker": N_SPEAKER}, SEED)}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "provenance"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
