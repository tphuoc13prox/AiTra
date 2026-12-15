"""Tighter filter after the failed D2 audit (split-data-gen-plan.md, Amendment 2026-12-14b). CPU only.

    PYTHONPATH=src python -m aitra.data.splits.clean       # v1 -> <splits>/v1-clean/, v1 stays untouched

Drops pairs, never edits one and never generates one. The same rules apply to train, dev and dev_unseen.
The convention is not a reason to drop: an item the sentence does not mention is shared by everyone.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from aitra.data.splits.surface import strip_diacritics
from aitra.parser.ft_data import SPLITS_DIR
from aitra.provenance import provenance

CLEAN_DIR = SPLITS_DIR.parent / "v1-clean"
SPLITS = ("train", "dev", "dev_unseen")

# Patterns whose own wording does not say what their stored answer says. All are Qwen3-4B seed lines.
BAD_PATTERNS = {
    "s35": "contradiction: the person who does not eat the dish is listed among its sharers",
    "s38": "contradiction: the excluded person is listed among the sharers",
    "s09": "'bao' + dish is stored as an own dish, elsewhere as a treat",
    "s11": "'bao' + dish is stored as an own dish, elsewhere as a treat",
    "s10": "unclear who shares the rest ('chia phần cho cả nhóm')",
}
NAMED_SHARERS = {"s36", "s37"}  # these name exactly three sharers; the stored answer also counts later people

_OPEN_GROUP = r"các bạn|bạn khác|ai khác|nhóm còn lại|mấy bạn"  # people the stored answer cannot list
_SHARE = r"chia|share|đều"
_NOBODY_PAYS = r"không ai trả (?:gì|ai)"
_TREAT = r"bao (?!gồm)"

# "bao nước" stores a list of drinks made by a word list. Folded names where that list is wrong or unsure.
_NOT_SURELY_DRINK = re.compile(r"cheesecake|chahan|nigiri|\bmaki\b|sua tuoi chien|tiger nau$|sua bien|sua chua|yaourt|"
                               r"yogurt|flan|ice cream|nuoc leo")
_MAYBE_DRINK = re.compile(r"^co ca\b|long island|o long|oolong|da xay|macc?hiato|pessi|pepsi|\btea\b|juice|latte|sinh to|"
                          r"\bbia\b|beer|ruou|\bwine\b|vodka")


def _has(pattern: str, sentence: str) -> bool:
    s = sentence.lower()
    return bool(re.search(rf"(?<!\w)(?:{pattern})", s) or re.search(rf"(?<!\w)(?:{strip_diacritics(pattern)})", s))


def _without_share(truth: dict, n_items: int) -> set[str]:
    """People in the answer who share no item at all."""
    taken = {a["item"] for a in truth["assignments"]}
    sharing = {p for a in truth["assignments"] for p in a["people"]}
    if len(taken) < n_items or any(a["units"] for a in truth["assignments"]):
        sharing |= set(truth["default_people"] or truth["people"])
    return set(truth["people"]) - sharing


def _unsure_drinks(rec: dict) -> bool:
    if "bao_nuoc" not in rec["families"]:
        return False
    drinks = {i for t in rec["truth"]["treats"] for i in t["items"] or ()}
    names = [strip_diacritics(" ".join(n.lower().split())) for n in rec["items"]]
    return any((_NOT_SURELY_DRINK if i in drinks else _MAYBE_DRINK).search(n) for i, n in enumerate(names))


def _unclear_border(rec: dict) -> bool:
    """A later owner's name with no separator before it, in a sentence that separates dishes with commas."""
    s, owners = rec["sentence"], {p for a in rec["truth"]["assignments"] if len(a["people"]) == 1 for p in a["people"]}
    starts = sorted(m.start() for p in owners for m in re.finditer(rf"(?<!\w){re.escape(p)}(?= (?:ăn|có|mua|cũng))", s))
    return "," in s and any(re.search(r"\w$", s[:i].rstrip()) and not re.search(r"(?:còn|mà|và|thì)$", s[:i].rstrip())
                            for i in starts[1:])


def reasons(rec: dict, template_sentence: str) -> list[str]:
    """Why a pair is dropped; empty = kept."""
    t, seed, s, out = rec["truth"], rec["seed_ids"][0], rec["sentence"], []
    if len(t["people"]) == 1:
        out.append("one person in the answer: the whole bill goes to them")
    if seed in BAD_PATTERNS:
        out.append(BAD_PATTERNS[seed])
    if seed in NAMED_SHARERS and len(t["people"]) > 4:
        out.append("the dish is also given to people the sentence does not list as sharers")
    if _without_share(t, len(rec["items"])):
        out.append("a person in the answer shares nothing")
    if _unsure_drinks(rec):
        out.append("treat of drinks: the stored drink list is wrong or unsure")
    if rec["source"] == "paraphrase":
        for pattern, why in ((_OPEN_GROUP, "paraphrase adds people who are not in the answer"),
                             (_NOBODY_PAYS, "paraphrase says nobody pays"), (_TREAT, "paraphrase adds a treat")):
            if _has(pattern, s) and not _has(pattern, template_sentence):
                out.append(why)
        if _has(_SHARE, template_sentence) and not _has(_SHARE, s):
            out.append("paraphrase lost the word that says the dish is shared")
        if _unclear_border(rec):
            out.append("paraphrase: unclear whose dish it is")
    return out


def _count(recs: list[dict], key) -> dict:
    return dict(sorted(Counter(map(key, recs)).items()))


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=SPLITS_DIR)
    ap.add_argument("--out", type=Path, default=CLEAN_DIR)
    ap.add_argument("--summary", type=Path)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    template = {r["id"]: r["sentence"] for r in _read(args.src / "templates.jsonl")}
    summary: dict = {"provenance": provenance({"src": str(args.src)}, 0), "splits": {}}
    dropped = []
    for split in SPLITS:
        kept, why_all, why_first = [], Counter(), Counter()
        recs = _read(args.src / f"pairs_{split}.jsonl")
        for rec in recs:
            why = reasons(rec, template[rec["template"]])
            if not why:
                kept.append(rec)
                continue
            why_all.update(why)
            why_first[why[0]] += 1
            dropped.append({"id": rec["id"], "split": split, "why": why})
        (args.out / f"pairs_{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept),
                                                       encoding="utf-8", newline="\n")
        summary["splits"][split] = {
            "before": len(recs), "after": len(kept), "dropped_by_any_rule": dict(why_all.most_common()),
            "dropped_by_first_rule": dict(why_first.most_common()),
            "by_source": {"before": _count(recs, lambda r: r["source"]), "after": _count(kept, lambda r: r["source"])},
            "by_first_pattern": {"before": _count(recs, lambda r: r["seed_ids"][0]),
                                 "after": _count(kept, lambda r: r["seed_ids"][0])}}
    (args.out / "dropped.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dropped),
                                            encoding="utf-8", newline="\n")
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    (args.out / "summary.json").write_text(text, encoding="utf-8")
    if args.summary:
        args.summary.write_text(text, encoding="utf-8")
    for split, s in summary["splits"].items():
        print(split, s["before"], "->", s["after"], s["by_source"], *s["dropped_by_any_rule"].items(), sep="\n   ")


if __name__ == "__main__":
    main()
