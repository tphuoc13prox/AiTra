"""Bill calculator: ``Receipt`` + ``SplitInstruction`` -> ``SplitResult``.

All arithmetic is exact (integers and ``fractions.Fraction``). Floats appear only in the
``PersonShare.exact`` display field and are never fed back into a computation.

How a bill is split
-------------------
1. **Item shares.** Each receipt line is shared by the people in its ``Assignment`` (equal
   split, by relative ``weights``, or by absolute ``units`` out of the line's ``quantity``).
   Lines without an assignment, and the units of a line nobody claimed, are shared equally
   by ``default_people`` (``None`` = everyone in ``people``).
2. **Treats** ("X bao") move covered shares to the payer, in the order listed: the whole
   share (``items=None``) or only the listed lines. ``covers=None`` means everyone but the payer.
3. **Adjustments.** Each person pays ``receipt.total * (their item share / sum of item
   amounts)``. Discount, service fee and VAT are therefore spread pro rata to item shares,
   and so is any gap between the printed total and the computed one (e.g. a restaurant that
   rounds its total). ``vat_included`` matters only for the display breakdown: the VAT line
   is not added again, because it is already inside the printed total.
   Use ``aitra.check`` first to catch misread receipts; the calculator never refuses a
   receipt whose numbers disagree, it always conserves the printed total.
4. **Rounding** to 1,000 VND, see ``docs/adr/0005-rounding-policy.md``.

Invariant: the exact shares add up to ``receipt.total`` exactly, before rounding.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Literal

from aitra.schema import PersonShare, Receipt, SplitInstruction, SplitResult

ROUND_UNIT = 1000
"""Amounts owed are rounded to this many VND."""

Rounding = Literal["largest_remainder", "nearest"]
DEFAULT_ROUNDING: Rounding = "largest_remainder"


class SplitError(ValueError):
    """The instruction cannot be applied to this receipt (bad index, nobody pays a line, ...)."""


def _dedupe(names: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(names))


def _weight(w: float) -> Fraction:
    # str() keeps the decimal the parser meant (0.1 -> 1/10, not the binary float).
    return Fraction(str(w))


def item_matrix(receipt: Receipt, instruction: SplitInstruction) -> dict[str, list[Fraction]]:
    """Exact VND share of every receipt line per person, after treats.

    Each column (line) sums to that line's ``amount`` exactly.
    """
    people = _dedupe(instruction.people)
    n = len(receipt.items)
    matrix = {p: [Fraction(0)] * n for p in people}

    default = people if instruction.default_people is None else _dedupe(instruction.default_people)

    def share_equally(i: int, amount: Fraction) -> None:
        if not default:
            raise SplitError(f"nobody pays for item {i} ({receipt.items[i].name!r}): default_people is empty")
        for p in default:
            matrix[p][i] += amount / len(default)

    seen: set[int] = set()
    for a in instruction.assignments:
        if a.item >= n:
            raise SplitError(f"assignment refers to item {a.item}, but the receipt has {n} items")
        if a.item in seen:
            raise SplitError(f"item {a.item} is assigned more than once")
        seen.add(a.item)
        item = receipt.items[a.item]
        if a.units is not None:
            # Absolute counts out of the line's quantity; the rest goes to default_people.
            quantity = _weight(item.quantity)
            units = [_weight(u) for u in a.units]
            if sum(units) > quantity:
                raise SplitError(
                    f"item {a.item} ({item.name!r}): units add up to {float(sum(units)):g}, "
                    f"more than the quantity {item.quantity:g}"
                )
            for person, u in zip(a.people, units):
                matrix[person][a.item] += item.amount * u / quantity
            rest = quantity - sum(units)
            if rest:
                share_equally(a.item, item.amount * rest / quantity)
        else:
            weights = [_weight(w) for w in a.weights] if a.weights is not None else [Fraction(1)] * len(a.people)
            total_weight = sum(weights)
            for person, w in zip(a.people, weights):
                matrix[person][a.item] += item.amount * w / total_weight

    for i, item in enumerate(receipt.items):
        if i not in seen:
            share_equally(i, Fraction(item.amount))

    for t in instruction.treats:
        if t.items is not None:
            bad = [i for i in t.items if i >= n]
            if bad:
                raise SplitError(f"treat by {t.payer} refers to items {bad}, but the receipt has {n} items")
        lines = range(n) if t.items is None else _dedupe(t.items)
        covered = people if t.covers is None else _dedupe(t.covers)
        for c in covered:
            if c == t.payer:
                continue
            for i in lines:
                matrix[t.payer][i] += matrix[c][i]
                matrix[c][i] = Fraction(0)
    return matrix


def _items_sum(receipt: Receipt) -> int:
    return sum(it.amount for it in receipt.items)


def _fractions(receipt: Receipt, instruction: SplitInstruction) -> tuple[dict[str, Fraction], dict[str, Fraction]]:
    """(item share in VND, fraction of the bill) per person."""
    matrix = item_matrix(receipt, instruction)
    items_sum = _items_sum(receipt)
    item_share = {p: sum(row, Fraction(0)) for p, row in matrix.items()}
    if items_sum == 0:
        if receipt.total != 0:
            raise SplitError("every item amount is 0, so a non-zero total cannot be spread pro rata")
        return item_share, {p: Fraction(0) for p in item_share}
    return item_share, {p: s / items_sum for p, s in item_share.items()}


def exact_shares(receipt: Receipt, instruction: SplitInstruction) -> dict[str, Fraction]:
    """Exact amount owed per person (VND, unrounded). Sums to ``receipt.total`` exactly."""
    _, frac = _fractions(receipt, instruction)
    return {p: receipt.total * f for p, f in frac.items()}


def round_half_up(x: Fraction | int, unit: int = ROUND_UNIT) -> int:
    """Round to the nearest multiple of ``unit``; halves go up."""
    return math.floor(Fraction(x) / unit + Fraction(1, 2)) * unit


def largest_remainder(values: dict[str, Fraction], target: int, unit: int = ROUND_UNIT) -> dict[str, int]:
    """Round each value to a multiple of ``unit`` so that the results sum to ``target``.

    Everyone is rounded down, then the ``(target - sum) / unit`` people with the largest
    remainders get one more ``unit``. Ties go to the alphabetically first name, so the
    result does not depend on the order people were listed in.
    """
    floors = {p: math.floor(v / unit) * unit for p, v in values.items()}
    extra, rest = divmod(target - sum(floors.values()), unit)
    if rest or not 0 <= extra <= len(values):
        raise ValueError(f"target {target} is not reachable from {values} with unit {unit}")
    order = sorted(values, key=lambda p: (-(values[p] - floors[p]), p))
    for p in order[:extra]:
        floors[p] += unit
    return floors


def split(
    receipt: Receipt,
    instruction: SplitInstruction,
    rounding: Rounding = DEFAULT_ROUNDING,
) -> SplitResult:
    """Split the bill. See the module docstring for the rules.

    ``rounding``:
      - ``"largest_remainder"``: rounded amounts sum to ``receipt.total`` rounded to 1,000 VND,
        so ``|rounding_diff| <= 500``.
      - ``"nearest"``: each person rounded to the nearest 1,000 VND on their own,
        so ``|rounding_diff| <= 500 * len(people)``.
    """
    item_share, frac = _fractions(receipt, instruction)
    exact = {p: receipt.total * f for p, f in frac.items()}

    if rounding == "largest_remainder":
        amounts = largest_remainder(exact, round_half_up(receipt.total))
    elif rounding == "nearest":
        amounts = {p: round_half_up(v) for p, v in exact.items()}
    else:
        raise ValueError(f"unknown rounding policy {rounding!r}")

    # Display breakdown in whole VND; each column sums to the receipt's printed component.
    vat_added = 0 if receipt.vat_included else receipt.vat

    def column(values: dict[str, Fraction]) -> dict[str, int]:
        # The exact column sum is a whole number (the printed component, or 0 when every
        # item amount is 0), so whole-VND largest remainder always reaches it.
        return largest_remainder(values, int(sum(values.values(), Fraction(0))), unit=1)

    items_col = column(item_share)
    discount_col = column({p: receipt.discount * f for p, f in frac.items()})
    fee_col = column({p: receipt.service_fee * f for p, f in frac.items()})
    vat_col = column({p: vat_added * f for p, f in frac.items()})

    shares = [
        PersonShare(
            person=p,
            items=items_col[p],
            discount=discount_col[p],
            service_fee=fee_col[p],
            vat=vat_col[p],
            exact=float(exact[p]),
            amount=amounts[p],
        )
        for p in exact
    ]
    return SplitResult(
        shares=shares,
        total=receipt.total,
        rounding_diff=sum(amounts.values()) - receipt.total,
    )
