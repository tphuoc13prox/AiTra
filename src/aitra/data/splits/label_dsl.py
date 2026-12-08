"""Short label format for Phuoc's hand-written test sentences → SplitInstruction.

Writing SplitInstruction JSON by hand is slow and error-prone, so each label is one line of
``;``-separated parts. Item numbers are **1-based** here (as on the receipt); the converter
turns them into the schema's 0-based indices.

    nguoi=Phước,Khôi,Nam        everyone at the table (optional if all are named below)
    1=Phước                     item 1 is Phước's
    4=Phước,Khôi                item 4 shared equally
    5=Phước:2,Nam:1             counts: Phước had 2 of item 5, Nam 1
    5=Phước:2                   Phước had 2; the rest of the line goes to con_lai/everyone
    con_lai=Khôi,Nam            items not listed are shared by Khôi and Nam (omit = everyone)
    bao=Nam                     Nam pays the whole bill
    bao=Nam[4,5]                Nam pays for items 4 and 5
    bao=Nam(Khôi)               Nam pays Khôi's share
    bao=Nam(Khôi)[3]            Nam pays Khôi's share of item 3

Example: ``1=Phước; 2=Phước; 3=Khôi; 4=Phước,Khôi``

Counts become schema ``units`` or ``weights`` through ``assignment_from_counts`` (the same
policy as the rule parser): fewer than the line's quantity → units, rest to ``default_people``.
"""

from __future__ import annotations

import re

from collections.abc import Sequence

from aitra.parser.canonical import assignment_from_counts
from aitra.schema import Assignment, SplitInstruction, Treat

_TREAT_RE = re.compile(r"^(?P<payer>[^()\[\]]+?)\s*(?:\((?P<covers>[^)]*)\))?\s*(?:\[(?P<items>[^\]]*)\])?$")


class LabelError(ValueError):
    pass


def _people(s: str) -> list[str]:
    out = [p.strip() for p in s.split(",") if p.strip()]
    if not out:
        raise LabelError(f"empty name list in {s!r}")
    return out


def _item(s: str, n_items: int) -> int:
    try:
        k = int(s.strip())
    except ValueError as e:
        raise LabelError(f"bad item number {s!r}") from e
    if not 1 <= k <= n_items:
        raise LabelError(f"item {k} out of range 1..{n_items}")
    return k - 1


def parse_label(label: str, n_items: int, quantities: Sequence[float | None] | None = None) -> SplitInstruction:
    people: list[str] = []
    explicit: list[str] | None = None
    assignments: dict[int, Assignment] = {}
    default: list[str] | None = None
    treats: list[Treat] = []

    def add(names: list[str]) -> None:
        for n in names:
            if n not in people:
                people.append(n)

    for part in (p.strip() for p in label.split(";")):
        if not part:
            continue
        if "=" not in part:
            raise LabelError(f"missing '=' in {part!r}")
        key, val = (x.strip() for x in part.split("=", 1))
        k = key.lower()
        if k == "nguoi":
            explicit = _people(val)
            add(explicit)
        elif k == "con_lai":
            default = _people(val)
            add(default)
        elif k == "bao":
            m = _TREAT_RE.match(val)
            if not m:
                raise LabelError(f"bad bao= value {val!r}")
            payer = m.group("payer").strip()
            covers = _people(m.group("covers")) if m.group("covers") is not None else None
            items = [_item(x, n_items) for x in m.group("items").split(",")] if m.group("items") is not None else None
            add([payer, *(covers or [])])
            treats.append(Treat(payer=payer, covers=covers, items=items))
        else:
            idx = _item(key, n_items)
            if idx in assignments:
                raise LabelError(f"item {key} labeled twice")
            names, weights = [], []
            for tok in _people(val):
                if ":" in tok:
                    n, w = tok.rsplit(":", 1)
                    names.append(n.strip())
                    try:
                        weights.append(float(w))
                    except ValueError as e:
                        raise LabelError(f"bad weight in {tok!r}") from e
                else:
                    names.append(tok)
            if weights and len(weights) != len(names):
                raise LabelError(f"item {key}: give a weight to every person or to none")
            add(names)
            if weights:
                q = quantities[idx] if quantities is not None else None
                if q is not None and sum(weights) > q:
                    # a line without "xN" is 1 unit: "1=Phước:2" there is a labeling error
                    raise LabelError(f"item {key}: counts {sum(weights):g} > quantity {q:g} (add xN to the item)")
                assignments[idx] = assignment_from_counts(idx, names, weights, q)
            else:
                assignments[idx] = Assignment(item=idx, people=names)

    if explicit is not None:
        extra = [p for p in people if p not in explicit]
        if extra:
            raise LabelError(f"names not in nguoi=: {extra}")
        people = explicit
    if not people:
        raise LabelError("no people")
    return SplitInstruction(
        people=people,
        assignments=[assignments[i] for i in sorted(assignments)],
        default_people=default,
        treats=treats,
    )
