"""Canonical form of a SplitInstruction, for exact-match comparison.

Many SplitInstructions mean the same split: an item listed with everyone vs. left to
``default_people=None``; weights [2, 2] vs. none; a treat with ``covers=None`` vs. every other
person; names typed "phước" vs. "Phước". ``canonical`` expands all of that so two instructions
compare equal iff they split the bill the same way. It is used by

- the Gate 3 metric (proposed): sentence-level exact match of ``canonical(pred) == canonical(gold)``;
- the synthetic-data filter: a generated sentence is kept only if its re-parse matches the
  program-computed answer.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from aitra.parser.text import norm_name
from aitra.schema import SplitInstruction

Share = tuple[tuple[str, Fraction], ...]


def _shares(people: list[str], weights: list[float] | None) -> Share:
    ws = weights or [1.0] * len(people)
    acc: dict[str, Fraction] = {}
    for p, w in zip(people, ws):
        k = norm_name(p)
        acc[k] = acc.get(k, Fraction(0)) + Fraction(w).limit_denominator(1000)
    total = sum(acc.values())
    return tuple(sorted((k, v / total) for k, v in acc.items()))


def canonical(instr: SplitInstruction, n_items: int) -> dict[str, Any]:
    people = sorted({norm_name(p) for p in instr.people})
    default = instr.default_people or instr.people
    by_item: dict[int, Share] = {}
    out_of_range = []
    for a in instr.assignments:
        if a.item >= n_items:
            out_of_range.append(a.item)
            continue
        by_item[a.item] = _shares(a.people, a.weights)  # last assignment of an index wins
    items = tuple(by_item.get(i, _shares(default, None)) for i in range(n_items))

    treats = []
    all_items = tuple(range(n_items))
    for t in instr.treats:
        payer = norm_name(t.payer)
        covers = tuple(sorted({norm_name(c) for c in (t.covers or instr.people)} - {payer}))
        tr_items = tuple(sorted(set(t.items))) if t.items is not None else all_items
        if covers and tr_items:
            treats.append((payer, covers, tr_items))
    return {
        "people": tuple(people),
        "items": items,
        "treats": tuple(sorted(treats)),
        "out_of_range": tuple(sorted(out_of_range)),
    }


def exact_match(pred: SplitInstruction, gold: SplitInstruction, n_items: int) -> bool:
    return canonical(pred, n_items) == canonical(gold, n_items)


def item_accuracy(pred: SplitInstruction, gold: SplitInstruction, n_items: int) -> float:
    """Share of receipt lines whose (person, share) split matches. Secondary metric."""
    if n_items == 0:
        return 1.0
    p, g = canonical(pred, n_items)["items"], canonical(gold, n_items)["items"]
    return sum(a == b for a, b in zip(p, g)) / n_items
