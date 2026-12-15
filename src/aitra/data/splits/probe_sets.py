"""Two dev sets for gaps the split-data-gen v1 dev sets cannot show (parser-ft-plan.md, 2026-12-14b).

    PYTHONPATH=src python -m aitra.data.splits.probe_sets          # writes <splits v1>/probes/ and its gold

Built by code from existing pairs: one name is replaced, or words are deleted, or a rest phrase is replaced
by printed item names. No new sentence is written. The same two functions can build training pairs.

- ``speaker``: one named person becomes "tui", "mình" or "tôi" everywhere in the sentence, ``Tôi`` in the gold.
- ``shared``: "X món A, Y món B, món C chia đều" from pairs that say "còn lại thì chia đều" / "cái khác chia
  đều". Three versions per pair: ``control`` (original sentence, fewer unmentioned items),
  ``named`` (the rest phrase replaced by the items left), ``bare`` (``named`` without "ăn"/"có" and without
  "cho N người"; people who were only counted leave the gold with it).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from aitra.data.splits.surface import _rename, strip_diacritics
from aitra.parser.ft_data import SPLITS_DIR, gold_record, pair_from_record
from aitra.parser.speaker import SPEAKER
from aitra.provenance import provenance
from aitra.schema import SplitInstruction

SEED = 20261214
PRONOUNS = ("tui", "mình", "tôi")
_TOK = re.compile(r"\w+|[^\w\s]")

ENGLISH_FRAME = {"had", "among"}  # the sentence frame is English: "tui had 1" is not a sentence
GROUP_WORDS = {"bọn", "bon", "tụi", "nhóm", "nhom", "nhà"}  # "bọn tui" = we, not the speaker alone
POINTING = {"kia"}  # "tui kia": one does not point at oneself
# "mình" after these reads as "oneself": allowed only for "tui" and "tôi"
REFLEXIVE_BEFORE = {"tự", "một", "riêng", "cả", "bao", "trả", "chịu", "cho", "gánh"}


def _rx(name: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)")


def _unaccented(rec: dict) -> bool:
    return "no_diacritics" in rec["surface"]


def _neighbours(sentence: str, m: re.Match) -> tuple[str, str]:
    before, after = _TOK.findall(sentence[:m.start()]), _TOK.findall(sentence[m.end():])
    return (before[-1].lower() if before else ""), (after[0].lower() if after else "")


def speaker_options(rec: dict, person: str) -> tuple[list[str], str]:
    """(pronouns that can replace ``person``, reason when there is none)."""
    s, others = rec["sentence"], [p for p in rec["truth"]["people"] if p != person]
    if person.startswith("Người "):
        return [], "anonymous"
    hits = list(_rx(person).finditer(s))
    if not hits:
        return [], "name not in the sentence as written"
    if any(_rx(person.lower()).search(q.lower()) or _rx(q.lower()).search(person.lower()) for q in others):
        return [], "name is part of another name"
    key = strip_diacritics if _unaccented(rec) else (lambda x: x)
    if any(_rx(key(person).lower()).search(key(it).lower()) for it in rec["items"]):
        return [], "name is also a word of an item"
    around = [_neighbours(s, m) for m in hits]
    if any(re.match(r"['’]s\b", s[m.end():]) for m in hits):
        return [], "English possessive"
    if any(a in POINTING for _, a in around):
        return [], "pointing word after the name"
    if any(b in GROUP_WORDS for b, _ in around):
        return [], "group word before the name"
    for q in others:  # "A B C cùng đi ăn": without a separator a pronoun has no clear end
        if re.search(rf"(?<!\w)(?:{re.escape(person)} {re.escape(q)}|{re.escape(q)} {re.escape(person)})(?!\w)", s):
            return [], "no separator to the next name"
    if _unaccented(rec):
        return ["tui"], ""  # "minh" and "toi" without accents are not mapped (Minh is a name)
    reflexive = _rx("mình").search(s) or any(b in REFLEXIVE_BEFORE for b, _ in around)
    return (["tui", "tôi"] if reflexive else list(PRONOUNS)), ""


def replace_person(rec: dict, person: str, pronoun: str) -> dict:
    s = rec["sentence"]

    def sub(m: re.Match) -> str:
        head = s[:m.start()].rstrip()
        start = not head or (head[-1] in ".!?" and m.start() > len(head))
        return pronoun.capitalize() if start else pronoun

    truth = _rename(SplitInstruction.model_validate(rec["truth"]), {person: SPEAKER})
    return {**rec, "id": f"{rec['id']}#{pronoun}", "base_id": rec["id"], "variant": pronoun, "person": person,
            "sentence": _rx(person).sub(sub, s), "truth": json.loads(truth.model_dump_json(exclude={"schema_version"}))}


def make_speaker(recs: list[dict], seed: int = SEED) -> tuple[list[dict], Counter]:
    """One speaker version per usable pair; the pronouns are kept in balance, the person is drawn at random."""
    out, why, used = [], Counter(), Counter()
    for rec in recs:
        if ENGLISH_FRAME & {t.lower() for t in _TOK.findall(rec["sentence"])}:
            why["English sentence frame"] += 1
            continue
        options = {p: speaker_options(rec, p) for p in rec["truth"]["people"]}
        good = sorted(p for p, (o, _) in options.items() if o)
        if not good:
            reasons = [r for _, r in options.values() if r != "anonymous"]
            why[Counter(reasons).most_common(1)[0][0] if reasons else "nobody is named"] += 1
            continue
        person = random.Random(f"{seed}-{rec['id']}").choice(good)
        pronoun = min(options[person][0], key=lambda w: (used[w], PRONOUNS.index(w)))
        used[pronoun] += 1
        out.append(replace_person(rec, person, pronoun))
    return out, why


REST = re.compile(r"(?<!\w)(?:(?:còn lại|con lai)(?= (?:thì|thi) (?:chia|share))|(?:cái khác|cai khac)(?= chia (?:đều|deu)))")
_OWN_VERB = r"(?:ăn|an|có|co)"


def make_shared(recs: list[dict], seed: int = SEED) -> tuple[list[dict], Counter]:
    """``control`` / ``named`` / ``bare`` versions of each usable pair."""
    out, why = [], Counter()
    for rec in recs:
        t = rec["truth"]
        own = t["assignments"]
        treated = {i for x in t["treats"] for i in (x["items"] or [])}
        left = [i for i in range(len(rec["items"])) if i not in {a["item"] for a in own} | treated]
        hits = REST.findall(rec["sentence"])
        if len({p for a in own for p in a["people"]}) < 2 or any(len(a["people"]) > 1 or a["units"] for a in own) \
                or t["default_people"] is not None or len(hits) != 1:
            why["not this pattern"] += 1
            continue
        names = [" ".join(it.lower().split()) for it in rec["items"]]
        usable = [i for i in left if re.fullmatch(r"[^\W\d_]+(?: [^\W\d_]+)*", names[i])
                  and not any(j != i and (names[i] in names[j] or names[j] in names[i]) for j in range(len(names)))]
        if not usable:
            why["no item left with a plain name"] += 1
            continue
        rng = random.Random(f"{seed}-{rec['id']}")
        shared = sorted(rng.sample(usable, min(len(usable), rng.choice((1, 2)))))
        keep = [i for i in range(len(rec["items"])) if i not in left or i in shared]
        new = {old: k for k, old in enumerate(keep)}
        truth = {**t, "assignments": [{**a, "item": new[a["item"]]} for a in own],
                 "treats": [{**x, "items": None if x["items"] is None else [new[i] for i in x["items"]]} for x in t["treats"]]}
        base = {**rec, "base_id": rec["id"], "items": [rec["items"][i] for i in keep],
                "quantities": [rec["quantities"][i] for i in keep], "truth": truth}
        said = (" va " if _unaccented(rec) else " và ").join(names[i] for i in shared)
        named = REST.sub(strip_diacritics(said) if _unaccented(rec) else said, rec["sentence"])
        versions = {"control": rec["sentence"], "named": named}
        bare = _bare(named, t["people"])
        if not re.search(r"\d+ (?:người|nguoi)(?!\w)", bare):
            versions["bare"] = bare
        for v, s in versions.items():
            row = {**base, "id": f"{rec['id']}#{v}", "variant": v, "sentence": s}
            if v == "bare":  # "cho 4 người" is gone, and with it the people who were only counted
                row["truth"] = {**truth, "people": [p for p in t["people"] if not p.startswith("Người ")]}
                SplitInstruction.model_validate(row["truth"])  # raises if a counted person was used elsewhere
            out.append(row)
    return out, why


def _bare(sentence: str, people: list[str]) -> str:
    """Deletions only: "ăn"/"có" right after a name, "riêng"/"luôn" before a comma, and "cho N người"."""
    for p in sorted(people, key=len, reverse=True):
        sentence = re.sub(rf"(?<!\w)({re.escape(p)}) {_OWN_VERB}(?= )", r"\1", sentence)
    sentence = re.sub(r" (?:riêng|rieng|luôn|luon)(?=,)", "", sentence)
    return re.sub(r" cho \d+ (?:người|nguoi)(?!\w)", "", sentence)


def read_pairs(split: str, root: Path = SPLITS_DIR) -> list[dict]:
    with (root / f"pairs_{split}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=SPLITS_DIR / "probes")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"provenance": provenance({"seed": SEED, "from": ["dev", "dev_unseen"]}, SEED)}
    for name, make in (("speaker", make_speaker), ("shared", make_shared)):
        rows = []
        for split in ("dev", "dev_unseen"):
            recs = read_pairs(split)
            made, why = make(recs)
            rows += made
            summary[f"{name}/{split}"] = {"pairs": len(recs), "used": len({r["base_id"] for r in made}),
                                          "by_variant": dict(Counter(r["variant"] for r in made)), "skipped": dict(why)}
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (args.out / f"{name}.jsonl").write_text(text, encoding="utf-8", newline="\n")
        gold = "".join(json.dumps(gold_record(pair_from_record(r)), ensure_ascii=False) + "\n" for r in rows)
        (args.out / f"gold-{name}.jsonl").write_text(gold, encoding="utf-8", newline="\n")
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "provenance"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
