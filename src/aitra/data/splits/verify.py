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

from collections import Counter
from dataclasses import dataclass

from aitra.data.splits.sample import Example
from aitra.parser.canonical import exact_match
from aitra.parser.rules import PHRASES, ParseError, _annotate, _item_refs, is_drink, parse_split
from aitra.parser.text import has_diacritics, norm_name, tokenize, tokens_equal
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

    known = {norm_name(p) for p in ex.truth.people}
    drinks = tuple(i for i, n in enumerate(ex.items) if is_drink(n))
    foods = tuple(i for i in range(len(ex.items)) if i not in drinks)
    elems = _annotate(toks, _item_refs(ex.items), drinks, foods)
    new_names = sorted({e.text for e in elems if e.kind == "name" and norm_name(e.text) not in known and e.text != "Tôi"})
    if new_names:
        reasons.append(f"new names {new_names}")

    nums = Counter(t.text for t in toks if t.is_number)
    if nums != Counter(ex.numbers):
        reasons.append(f"numbers {dict(nums)} != {dict(Counter(ex.numbers))}")

    matched = {i for e in elems if e.kind == "item" and not e.soft for i in e.items}
    lost = sorted(i for i in ex.mentions if i not in matched)
    if lost:
        reasons.append(f"items no longer mentioned {lost}")

    for fam in ex.families:
        kinds = FAMILY_MARKERS.get(fam)
        if kinds and not any(_has_kind(sentence, k) for k in kinds):
            reasons.append(f"{fam}: lost marker {kinds}")
    return Check(not reasons, reasons)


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
