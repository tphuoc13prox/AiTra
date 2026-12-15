"""Filter for generated sentences: keep a pair only if the sentence still means the answer.

Two independent checks, recorded per pair so the selection bias can be measured:

- ``check_invariants``: cheap string checks against what the template put in — every person
  still named and no new name invented, the same numbers, every item still mentioned, and the
  family's key word still present (a treat still has "bao/trả/...", a rest clause "còn lại"...).
- ``rules_agree``: the keyword-rule parser re-parses the sentence to the program-computed answer.

Keeping only rules-agreeing pairs would teach the fine-tune exactly what the rules already do,
and Gate 3 compares against those rules. So pairs that fail the rules but pass the invariants
are kept if a second, model-based check (round-trip parse by the paraphrase model, milestone 2)
also recovers the answer. ``verdict`` returns which path accepted the pair.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from aitra.data.splits.sample import Example
from aitra.parser.canonical import exact_match
from aitra.parser.rules import PHRASES, ParseError, _annotate, _item_refs, is_drink, parse_split
from aitra.parser.text import fold, has_diacritics, nfc, norm_name, tokenize, tokens_equal
from aitra.schema import LineItem

# Which keyword kind each family must still contain after paraphrasing.
FAMILY_MARKERS = {
    "deu": ("share", "everyone"),
    "sl_le": ("share", "everyone", "rest"),
    "con_lai": ("rest",),
    "bao": ("treat",),
    "bao_mon": ("treat",),
    "bao_nuoc": ("treat",),
    "tra_phan": ("treat",),
    "tru": ("exclude",),
}


# Amendment 2026-12-11: money words a paraphrase may not add. Accented forms always count; of the
# unaccented forms only those that cannot be another word (not "ngan"/"dong"/"d", which may be
# "ngán"/"đông"/"đi"; not "k", which is also "không").
MONEY_WORDS = {"nghìn", "ngàn", "đ", "đồng", "vnđ", "vnd", "triệu", "%"}
MONEY_FOLDED = {"nghin", "trieu", "vnd"}
_DIGITS = re.compile(r"[0-9]+")


def _digit_runs(text: str) -> Counter:
    """Every digit run, also inside tokens such as "50k" or "000đ"."""
    return Counter(_DIGITS.findall(nfc(text)))


def _money_words(text: str) -> Counter:
    return Counter(fold(t.lower) for t in tokenize(text) if t.lower in MONEY_WORDS or t.lower in MONEY_FOLDED)


@dataclass
class Check:
    ok: bool
    reasons: list[str]


def _has_kind(sentence: str, kind: str) -> bool:
    toks = tokenize(sentence)
    acc = any(has_diacritics(t.text) for t in toks)
    for i in range(len(toks)):
        for ph in PHRASES[kind]:
            parts = ph.split()
            if i + len(parts) <= len(toks) and all(tokens_equal(toks[i + k], parts[k], acc) for k in range(len(parts))):
                return True
    return False


def check_invariants(sentence: str, ex: Example) -> Check:
    reasons = []
    toks = tokenize(sentence)
    lowered = " ".join(t.lower for t in toks)
    for person in ex.truth.people:
        if person.startswith("Người "):
            continue
        if f" {norm_name(person)} " not in f" {lowered} ":
            reasons.append(f"missing person {person!r}")

    # Amendment 2026-12-10: a word read as a name is "new" only if it is not a word of a known person
    # (two-word names may be read word by word) and the template itself did not already have it
    # (model-written seeds may start a clause with a capitalized word, e.g. "Tức là").
    known = {norm_name(p) for p in ex.truth.people} | {norm_name(w) for p in ex.truth.people for w in p.split()}
    drinks = tuple(i for i, n in enumerate(ex.items) if is_drink(n))
    foods = tuple(i for i in range(len(ex.items)) if i not in drinks)
    refs = _item_refs(ex.items)
    elems = _annotate(toks, refs, drinks, foods)
    in_template = {norm_name(e.text) for e in _annotate(tokenize(ex.sentence), refs, drinks, foods) if e.kind == "name"}
    new_names = sorted({e.text for e in elems if e.kind == "name" and norm_name(e.text) not in known | in_template
                        and e.text != "Tôi"})
    if new_names:
        reasons.append(f"new names {new_names}")

    # The digits the template has (its slot numbers plus any digit the seed line itself contains).
    nums = Counter(t.text for t in toks if t.is_number)
    want = Counter(t.text for t in tokenize(ex.sentence) if t.is_number)
    if nums != want:
        reasons.append(f"numbers {dict(nums)} != {dict(want)}")
    # Amendment 2026-12-11: no number or money token the template did not have (a paraphrase that adds
    # "ai cũng đóng 50k" states an amount the computed split may contradict).
    new_runs = _digit_runs(sentence) - _digit_runs(ex.sentence)
    new_money = _money_words(sentence) - _money_words(ex.sentence)
    if new_runs or new_money:
        reasons.append(f"new number/money tokens {sorted(new_runs.elements()) + sorted(new_money.elements())}")

    matched = {i for e in elems if e.kind == "item" and not e.soft for i in e.items}
    lost = sorted(i for i in ex.mentions if i not in matched)
    if lost:
        reasons.append(f"items no longer mentioned {lost}")

    for fam in ex.families:
        # Required only if the template has one (Amendment 2026-12-09: seeds come from a model and
        # may say it without the rules' keywords).
        kinds = FAMILY_MARKERS.get(fam, ())
        if any(_has_kind(ex.sentence, k) for k in kinds) and not any(_has_kind(sentence, k) for k in kinds):
            reasons.append(f"{fam}: lost marker {kinds}")
    return Check(not reasons, reasons)


def unmentioned_items(rec: dict) -> list[int]:
    """Items of a stored pair that its sentence does not name (for the audit screen; decides no label).

    Short names can fit several lines ("trà"). If one of them has an owner or a treat, the word means that one.
    """
    drinks = tuple(i for i, n in enumerate(rec["items"]) if is_drink(n))
    foods = tuple(i for i in range(len(rec["items"])) if i not in drinks)
    own = {a["item"] for a in rec["truth"]["assignments"]} | {i for t in rec["truth"]["treats"] for i in t["items"] or ()}
    named = set(own)
    for e in _annotate(tokenize(rec["sentence"]), _item_refs(rec["items"]), drinks, foods):
        if e.kind == "item" and not e.soft and not own & set(e.items):
            named |= set(e.items)
    return [i for i in range(len(rec["items"])) if i not in named]


def rules_agree(sentence: str, ex: Example) -> bool:
    items = [LineItem(name=n, quantity=q, amount=0) for n, q in zip(ex.items, ex.quantities)]
    try:
        return exact_match(parse_split(sentence, items), ex.truth, len(items), ex.quantities)
    except (ParseError, ValueError):
        return False


def verdict(sentence: str, ex: Example, roundtrip_ok: bool | None = None) -> str:
    """'rules' | 'roundtrip' | 'pending_roundtrip' | 'reject'."""
    inv = check_invariants(sentence, ex)
    if not inv.ok:
        return "reject"
    if rules_agree(sentence, ex):
        return "rules"
    if roundtrip_ok is None:
        return "pending_roundtrip"
    return "roundtrip" if roundtrip_ok else "reject"
