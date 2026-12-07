"""Consistency check for a ``Receipt`` read from a photo.

The reader copies printed numbers and never computes, so the receipt's own arithmetic is a
free test of the reading:

- **C1** (only if a subtotal is printed): sum of line amounts == subtotal
- **C2**: sum of line amounts - discount + service fee + VAT (unless ``vat_included``) == total

Each holds within ``tolerance`` VND (restaurants round totals). When a constraint fails,
``check`` lists *suspects*: single-field corrections that would make the receipt consistent
(or at least fix one of the failing constraints), ranked by how likely they are to be the
misread. The app shows the top suspect, lets the user edit that line, applies the edit with
``apply_fix`` or by hand, and calls ``check`` again.

Line-level ``quantity x unit_price != amount`` mismatches are reported as ``line_warnings``.
They do not fail the check on their own (lines can carry per-line discounts), but they raise
the rank of a suspect whose correction matches ``quantity x unit_price``.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Literal, get_args

from pydantic import BaseModel

from aitra.schema import LineItem, Receipt

DEFAULT_TOLERANCE = 500
"""VND. Totals rounded to 1,000 by the restaurant differ by at most 500; misread digits in
VND prices almost always differ by 1,000 or more."""

MISSING_ITEM_NAME = "(dòng chưa đọc được)"

Field = Literal["item", "missing_item", "subtotal", "discount", "service_fee", "vat", "vat_included", "total"]


class Suspect(BaseModel):
    """One possible misread and the value that would fix it."""

    field: Field
    index: int | None = None
    """Item index for ``field == "item"``."""
    current: int | bool | None
    suggested: int | bool
    full_fix: bool
    """True if this one correction makes every constraint pass."""
    score: float
    """Rough plausibility in [0, 1]; only the order matters."""
    reason: str


class CheckResult(BaseModel):
    ok: bool
    tolerance: int
    items_sum: int
    computed_total: int
    """items_sum - discount + service_fee + (vat unless vat_included)."""
    total_diff: int
    """Printed total - computed_total."""
    subtotal_diff: int | None
    """Printed subtotal - items_sum, or None if no subtotal is printed."""
    line_warnings: list[int]
    """Item indices where quantity x unit_price differs from the printed amount."""
    suspects: list[Suspect]
    """Most likely first; empty when ok."""


def _computed_total(r: Receipt) -> int:
    return sum(it.amount for it in r.items) - r.discount + r.service_fee + (0 if r.vat_included else r.vat)


def _violations(r: Receipt, tol: int) -> int:
    items_sum = sum(it.amount for it in r.items)
    bad = int(abs(r.total - _computed_total(r)) > tol)
    if r.subtotal is not None:
        bad += int(abs(r.subtotal - items_sum) > tol)
    return bad


def line_expected(item: LineItem) -> int | None:
    """quantity x unit_price rounded half up to whole VND, or None without a unit price."""
    if item.unit_price is None:
        return None
    return math.floor(Fraction(str(item.quantity)) * item.unit_price + Fraction(1, 2))


def _osa_distance(a: str, b: str) -> int:
    """Edit distance with adjacent transpositions (optimal string alignment)."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = int(a[i - 1] != b[j - 1])
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len(a)][len(b)]


def ocr_plausible(read: int, true: int) -> bool:
    """Could ``true`` have been misread as ``read``? One digit wrong, added, dropped or two
    adjacent digits swapped; or a factor of 1,000 (thousands separator "45.000" read as 45)."""
    if read == true:
        return False
    if read * 1000 == true or true * 1000 == read:
        return True
    return _osa_distance(str(read), str(true)) <= 1


COMMON_RATES: dict[str, tuple[int, ...]] = {
    "service_fee": (5, 10),
    "vat": (5, 8, 10),
    "discount": (5, 10, 15, 20, 25, 30, 50),
}
"""Percentages Vietnamese restaurants commonly print for each adjustment."""


def _common_rate(r: Receipt, name: str, value: int, tol: int) -> int | None:
    """The common percentage ``value`` is of a plausible base for adjustment ``name``, if any."""
    items_sum = sum(it.amount for it in r.items)
    if name == "discount":
        bases = [items_sum]
    elif name == "service_fee":
        bases = [items_sum - r.discount, items_sum]
    else:
        bases = [items_sum - r.discount + r.service_fee, items_sum - r.discount, items_sum]
    for rate in COMMON_RATES[name]:
        if any(b > 0 and abs(value - Fraction(rate * b, 100)) <= tol for b in bases):
            return rate
    return None


def apply_fix(receipt: Receipt, suspect: Suspect) -> Receipt:
    """Return a copy of ``receipt`` with the suspect's suggested value applied."""
    if suspect.field == "item":
        items = [it.model_copy() for it in receipt.items]
        items[suspect.index] = items[suspect.index].model_copy(update={"amount": int(suspect.suggested)})
        return receipt.model_copy(update={"items": items})
    if suspect.field == "missing_item":
        items = [*receipt.items, LineItem(name=MISSING_ITEM_NAME, amount=int(suspect.suggested))]
        return receipt.model_copy(update={"items": items})
    return receipt.model_copy(update={suspect.field: suspect.suggested})


def check(receipt: Receipt, tolerance: int = DEFAULT_TOLERANCE, max_suspects: int = 5) -> CheckResult:
    r = receipt
    items_sum = sum(it.amount for it in r.items)
    computed = _computed_total(r)
    total_diff = r.total - computed
    subtotal_diff = None if r.subtotal is None else r.subtotal - items_sum
    line_warnings = [
        i for i, it in enumerate(r.items) if (e := line_expected(it)) is not None and abs(e - it.amount) > tolerance
    ]
    before = _violations(r, tolerance)

    suspects: list[Suspect] = []
    if before:
        candidates: list[tuple[Field, int | None, int | bool | None, int | bool, float, str]] = []

        # Item lines: shift one amount so the items agree with the subtotal or the total.
        deltas = {d for d in (subtotal_diff, total_diff) if d is not None and abs(d) > tolerance}
        for d in sorted(deltas):
            for i, it in enumerate(r.items):
                new = it.amount + d
                if new < 0:
                    continue
                score, why = 0.1, ["shifts the item sum by %+d" % d]
                expected = line_expected(it)
                if expected is not None:
                    if abs(new - expected) <= tolerance:
                        score += 0.6
                        why.append("matches quantity x unit price")
                    elif abs(it.amount - expected) <= tolerance:
                        score -= 0.05
                if ocr_plausible(it.amount, new):
                    score += 0.25
                    why.append("looks like a one-digit misread")
                candidates.append(("item", i, it.amount, new, score, "; ".join(why)))
            if d > 0:
                candidates.append(("missing_item", None, None, d, 0.15, f"a line worth {d} may be missing"))

        if r.subtotal is not None:
            s = 0.3 + (0.25 if ocr_plausible(r.subtotal, items_sum) else 0)
            candidates.append(("subtotal", None, r.subtotal, items_sum, s, "subtotal = sum of lines"))

        s = 0.3 + (0.25 if ocr_plausible(r.total, computed) else 0)
        candidates.append(("total", None, r.total, computed, s, "total = lines - discount + fee + VAT"))

        adjustments: list[tuple[Field, int, int]] = [
            ("discount", r.discount, r.discount - total_diff),
            ("service_fee", r.service_fee, r.service_fee + total_diff),
        ]
        if not r.vat_included:
            adjustments.append(("vat", r.vat, r.vat + total_diff))
        for name, cur, new in adjustments:
            if new < 0 or new == cur:
                continue
            if cur == 0:
                s, why = 0.2, f"{name} line may have been missed"
            else:
                s = 0.2 + (0.25 if ocr_plausible(cur, new) else 0)
                why = f"{name} makes the total match"
            rate = _common_rate(r, name, new, tolerance)
            if rate is not None:
                s += 0.4
                why += f"; {rate}% of the bill"
            candidates.append((name, None, cur, new, s, why))

        if r.vat:
            candidates.append(
                ("vat_included", None, r.vat_included, not r.vat_included, 0.5, "VAT counted the other way")
            )

        for field, index, cur, new, score, why in candidates:
            fixed = apply_fix(r, Suspect(field=field, index=index, current=cur, suggested=new,
                                         full_fix=False, score=0, reason=""))
            after = _violations(fixed, tolerance)
            if after >= before:
                continue
            full = after == 0
            suspects.append(
                Suspect(field=field, index=index, current=cur, suggested=new, full_fix=full,
                        score=round(score if full else score * 0.4, 3), reason=why)
            )
        order = {f: k for k, f in enumerate(get_args(Field))}
        suspects.sort(key=lambda s: (not s.full_fix, -s.score, order[s.field], s.index or 0))
        suspects = suspects[:max_suspects]

    return CheckResult(
        ok=before == 0,
        tolerance=tolerance,
        items_sum=items_sum,
        computed_total=computed,
        total_diff=total_diff,
        subtotal_diff=subtotal_diff,
        line_warnings=line_warnings,
        suspects=suspects,
    )
