"""Canonical form and exact match for SplitInstructions: thin wrappers over S5's official form.

ADR-0003 §7 makes ``aitra.eval.metrics.canonical_split`` / ``score_split`` the one official
implementation, and S3's tools delegate to it. So the synthetic-data filter (``data/splits/verify``)
and the Gate 3 metric use exactly the same equivalence:

- people compared NFC + casefold; speaker written ``Tôi``; counted-only people ``Người 1..N``,
  matched up to relabeling by ``score_split``;
- an item left to ``default_people``, listed with everyone, or with equal weights is the same;
- every line has a quantity: the printed one, or 1 when none is printed (schema default; at
  Gate 3 the ``xN`` suffix, else 1). ``units`` resolve against it, the rest to ``default_people``;
- a treat covering nobody else is dropped; ``covers=None`` / ``items=None`` mean everyone / all;
- not resolvable (``NonCanonical``): an item index out of range, two assignments for one item,
  units above the quantity, ``default_people == []``.

``assignment_from_counts`` is S3's own policy for turning counts said in a sentence into
``units`` or ``weights``; the rule parser, the label converter and the generator share it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from aitra.eval.metrics import NonCanonical, canonical_split, score_split
from aitra.schema import Assignment, SplitInstruction

__all__ = ["NonCanonical", "assignment_from_counts", "canonical", "exact_match", "item_accuracy"]


def _quantities(n_items: int, quantities: Sequence[float | None] | None) -> list[float]:
    """No list, or a None entry, means no printed quantity: 1 (coordinator rule, 8 Dec)."""
    if quantities is None:
        return [1.0] * n_items
    if len(quantities) != n_items:
        raise ValueError(f"{len(quantities)} quantities for {n_items} items")
    return [1.0 if q is None else float(q) for q in quantities]


def assignment_from_counts(item: int, people: list[str], counts: list[float], quantity: float | None) -> Assignment:
    """Turn "Phước 2, Nam 1" (counts said in the sentence) into an Assignment.

    ``quantity`` None means none printed: 1. Counts below the line's quantity → ``units`` (rest to
    default_people); equal counts reaching it → equal split; otherwise → relative ``weights``.
    One person counted above the quantity ("1=Phước:2" on a line without xN) is a forgotten xN:
    S5's ``check_sentences_tsv`` refuses such gold rows (S3's checker CLI calls it).
    """
    q = 1.0 if quantity is None else quantity
    total = sum(counts)
    if total < q:
        return Assignment(item=item, people=people, units=counts)
    if len(set(counts)) == 1:
        return Assignment(item=item, people=people)
    return Assignment(item=item, people=people, weights=counts)


def canonical(instr: SplitInstruction, n_items: int, quantities: Sequence[float | None] | None = None) -> dict[str, Any]:
    """``canonical_split`` with S3's call shape. Raises ``NonCanonical`` if not resolvable."""
    return canonical_split(instr, _quantities(n_items, quantities))


def exact_match(pred: SplitInstruction, gold: SplitInstruction, n_items: int,
                quantities: Sequence[float | None] | None = None) -> bool:
    """Gate 3 exact match (``score_split``): False if ``pred`` is not resolvable."""
    return bool(score_split(pred, gold, _quantities(n_items, quantities))["exact"])


def item_accuracy(pred: SplitInstruction, gold: SplitInstruction, n_items: int,
                  quantities: Sequence[float | None] | None = None) -> float:
    """Share of receipt lines whose split matches (secondary metric)."""
    if n_items == 0:
        return 1.0
    s = score_split(pred, gold, _quantities(n_items, quantities))
    return s["items_ok"] / s["items_n"]
