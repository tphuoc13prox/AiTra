"""Why FT-2 scores lower than FT-1 on the original dev sets (parser-ft-plan.md, 2026-12-14h and 14i). CPU only.

    PYTHONPATH=src python -m aitra.parser.dropped_report draw --pred <dir> --out <scratch>/sample.jsonl
    PYTHONPATH=src python -m aitra.parser.dropped_report report --pred <dir> --marks <scratch>/marks.json --out results/...json

``draw`` writes sentences and answers, so its output stays outside the repository. ``report`` writes counts, ids and marks.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from aitra.data.splits.clean import CLEAN_DIR
from aitra.parser.ft2_run import FINAL, FT1_PRED, _read, scores
from aitra.parser.ft_data import SPLITS_DIR, pair_from_record
from aitra.parser.probe_report import instruction
from aitra.provenance import provenance

N, SEED = 60, 20261217
PRED = {"dev": "ep2-dev", "dev_unseen": "dev_unseen"}
LABEL = ("right", "unclear", "wrong")  # the stored answer against the sentence and the convention
ANSWER = ("right", "possible", "wrong")  # FT-2's answer against the same; "possible" only where the sentence is unclear


def load(pred: Path) -> dict[str, dict]:
    out = {}
    for split, name in PRED.items():
        new, rows = scores(split, pred / f"{name}.jsonl")
        old, _ = scores(split, SPLITS_DIR / "pred" / f"{FT1_PRED[split]}.jsonl")
        kept, lines = set(_read(CLEAN_DIR / f"pairs_{split}.jsonl")), _read(pred / f"{name}.jsonl")
        for i, r in rows.items():
            out[i] = {"split": split, "kept": i in kept, "ft2": new[i], "ft1": old[i], "rec": r, "line": lines[i]}
    return out


def draw(x: dict[str, dict]) -> list[str]:
    """A plain random sample of the dropped pairs that FT-2 misses."""
    return random.Random(SEED).sample(sorted(i for i, v in x.items() if not v["kept"] and not v["ft2"]), N)


def counts(x: dict[str, dict]) -> dict:
    out = {}
    for split in PRED:
        for group, kept in (("cleaned", True), ("dropped", False)):
            v = [r for r in x.values() if r["split"] == split and r["kept"] is kept]
            out[f"{split}/{group}"] = {"n": len(v), "ft2_wrong": sum(not r["ft2"] for r in v), "ft1_wrong": sum(not r["ft1"] for r in v),
                                       "only_ft2_wrong": sum(r["ft1"] > r["ft2"] for r in v), "only_ft1_wrong": sum(r["ft2"] > r["ft1"] for r in v)}
    return out


def by_line(x: dict[str, dict], why: dict[str, list[str]]) -> list[dict]:
    groups: dict = {}
    for i, v in x.items():
        if not v["kept"]:
            g = groups.setdefault((v["split"], v["rec"]["seed_ids"][0], why[i][0]), Counter())
            g.update(n=1, ft2_wrong=int(not v["ft2"]), ft1_wrong=int(not v["ft1"]))
    return [{"split": s, "seed_line": p, "why_dropped": w, **c} for (s, p, w), c in sorted(groups.items())]


def rest_to_some(rec: dict) -> bool:
    """The dishes nobody is named for go to some of the people, not to everyone ("còn lại An và Bình chia")."""
    d = rec["truth"]["default_people"]
    return d is not None and set(d) != set(rec["truth"]["people"])


SKILLS = {"rest_to_some": rest_to_some, "exclusion": lambda r: "tru" in r["families"]}


def skills(x: dict[str, dict]) -> dict:
    """Two skills the filter thinned out: seed lines that train them, and both models on every dev pair that needs them."""
    out = {}
    for name, has in SKILLS.items():
        train = {m: Counter(r["seed_ids"][0] for r in _read(p).values() if has(r))
                 for m, p in (("ft1", SPLITS_DIR / "pairs_train.jsonl"), ("ft2", FINAL / "pairs_train.jsonl"))}
        dev = {}
        for split in PRED:
            for group, kept in (("cleaned", True), ("dropped", False)):
                v = [r for r in x.values() if r["split"] == split and r["kept"] is kept and has(r["rec"])]
                dev[f"{split}/{group}"] = {"n": len(v), "ft2_right": sum(r["ft2"] for r in v), "ft1_right": sum(r["ft1"] for r in v),
                                           "seed_lines": Counter(r["rec"]["seed_ids"][0] for r in v)}
        out[name] = {"train_pairs_by_seed_line": train, "dev": dev}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["draw", "report"])
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--marks", type=Path, help="{id: [label, answer, short cause]}")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    x = load(args.pred)
    ids = draw(x)
    if args.cmd == "draw":
        rows = []
        for i in ids:
            r = x[i]["rec"]
            got = instruction(x[i]["line"], len(pair_from_record(r).items))
            rows.append({"id": i, "line": r["seed_ids"][0], "items": r["items"], "sentence": r["sentence"], "truth": r["truth"],
                         "ft2": None if got is None else got.model_dump(mode="json")})
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return
    marks = json.loads(args.marks.read_text(encoding="utf-8"))
    if set(marks) != set(ids) or any(m[0] not in LABEL or m[1] not in ANSWER for m in marks.values()):
        raise SystemExit("the marks do not fit the drawn sample")
    why = {r["id"]: r["why"] for r in _read(CLEAN_DIR / "dropped.jsonl").values()}
    doc = {"descriptive_only": True, "counts": counts(x), "dropped_by_seed_line": by_line(x, why), "skills": skills(x),
           "sample": {"n": N, "seed": SEED, "drawn_from": sum(not v["kept"] and not v["ft2"] for v in x.values()),
                      "read_by": "S3, the session that wrote the filter; not blind, not a human audit",
                      "label": Counter(m[0] for m in marks.values()), "ft2_answer": Counter(m[1] for m in marks.values()),
                      "label/ft2_answer": Counter(f"{m[0]}/{m[1]}" for m in marks.values()),
                      "marks": {i: {"seed_line": x[i]["rec"]["seed_ids"][0], "label": m[0], "ft2_answer": m[1], "cause": m[2]}
                                for i, m in marks.items()}},
           "provenance": provenance({"pred": str(args.pred), "n": N, "seed": SEED}, SEED)}
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"counts": doc["counts"], **{k: v for k, v in doc["sample"].items() if k != "marks"}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
