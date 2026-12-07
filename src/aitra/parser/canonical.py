"""Canonical form of a SplitInstruction, for exact-match comparison.

Many SplitInstructions mean the same split: an item listed with everyone vs. left to
``default_people=None``; weights [2, 2] vs. none; a treat with ``covers=None`` vs. every other
person; names typed "phước" vs. "Phước". ``canonical`` expands all of that so two instructions
compare equal iff they split the bill the same way. It is used by

- the Gate 3 metric (proposed): sentence-level exact match of ``canonical(pred) == canonical(gold)``;
- the synthetic-data filter: a generated sentence is kept only if its re-parse matches the
  program-computed answer.

Units (schema v0.2): ``Assignment.units`` are absolute counts out of the line's quantity, the
rest going to ``default_people``. With quantities known they resolve to fractions like weights,
so "Phước:2, Nam:1" as weights and as units on a line of 3 compare equal. Without quantities,
units stay in raw form and only equal identical units.

S5's ``aitra.eval.metrics.canonical_split`` is the official Gate 3 form; once it lands this
module becomes a thin wrapper around it.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from collections.abc import Sequence

from aitra.parser.text import norm_name
from aitra.schema import Assignment, SplitInstruction

Share = tuple


def _frac(x: float) -> Fraction:
    return Fraction(x).limit_denominator(1000)


def _shares(people: list[str], weights: list[float] | None) -> Share:
    ws = weights or [1.0] * len(people)
    acc: dict[str, Fraction] = {}
    for p, w in zip(people, ws):
        k = norm_name(p)
        acc[k] = acc.get(k, Fraction(0)) + _frac(w)
    total = sum(acc.values())
    return tuple(sorted((k, v / total) for k, v in acc.items()))


def _unit_shares(a: Assignment, default: list[str], quantity: float | None) -> Share:
    units = a.units or []
    if quantity is None:
        return ("units", tuple(sorted((norm_name(p), _frac(u)) for p, u in zip(a.people, units))))
    q = _frac(quantity)
    rest = q - sum(_frac(u) for u in units)
    if rest < 0:
        return ("invalid_units",)
    acc: dict[str, Fraction] = {}
    for p, u in zip(a.people, units):
        acc[norm_name(p)] = acc.get(norm_name(p), Fraction(0)) + _frac(u) / q
    if rest > 0:
        keys = sorted({norm_name(p) for p in default})
        for k in keys:
            acc[k] = acc.get(k, Fraction(0)) + rest / q / len(keys)
    return tuple(sorted(acc.items()))


def assignment_from_counts(item: int, people: list[str], counts: list[float], quantity: float | None) -> Assignment:
    """Turn "Phước 2, Nam 1" (counts said in the sentence) into an Assignment.

    Shared by the rule parser and the label converter so both apply the same policy:
    counts below the line's quantity → ``units`` (rest to default_people); a lone person with a
    count on a line of unknown quantity → ``units``; equal counts covering the line → equal
    split; otherwise → relative ``weights``.
    """
    total = sum(counts)
    if (quantity is not None and total < quantity) or (quantity is None and len(people) == 1):
        return Assignment(item=item, people=people, units=counts)
    if len(set(counts)) == 1:
        return Assignment(item=item, people=people)
    return Assignment(item=item, people=people, weights=counts)


def canonical(instr: SplitInstruction, n_items: int, quantities: Sequence[float | None] | None = None) -> dict[str, Any]:
    people = sorted({norm_name(p) for p in instr.people})
    default = instr.default_people or instr.people
    by_item: dict[int, Share] = {}
    out_of_range = []
    for a in instr.assignments:
        if a.item >= n_items:
            out_of_range.append(a.item)
            continue
        if a.units is not None:  # last assignment of an index wins
            q = quantities[a.item] if quantities is not None else None
            by_item[a.item] = _unit_shares(a, default, q)
        else:
            by_item[a.item] = _shares(a.people, a.weights)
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


def exact_match(pred: SplitInstruction, gold: SplitInstruction, n_items: int,
                quantities: Sequence[float | None] | None = None) -> bool:
    return canonical(pred, n_items, quantities) == canonical(gold, n_items, quantities)


def item_accuracy(pred: SplitInstruction, gold: SplitInstruction, n_items: int,
                  quantities: Sequence[float | None] | None = None) -> float:
    """Share of receipt lines whose (person, share) split matches. Secondary metric."""
    if n_items == 0:
        return 1.0
    p, g = canonical(pred, n_items, quantities)["items"], canonical(gold, n_items, quantities)["items"]
    return sum(a == b for a, b in zip(p, g)) / n_items
