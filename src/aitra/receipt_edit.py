"""Edits the user makes to a receipt that change who pays what, without changing the bill.

A discount printed once on the bill ("mua 2 tặng 1: -15.000") may belong to one line only. The split
spreads a bill-level discount over every line by amount (``aitra.calc``). Attaching it to its line
moves it into that line's amount instead: the line, the discount and the printed subtotal each go
down by the same amount, so the check still holds and the total is unchanged. The line's people
then get the whole discount. Service fee and VAT follow the lines' new amounts.

A discount that is not attached is left exactly as it was.
"""

from __future__ import annotations

from aitra.schema import Receipt


class DiscountError(ValueError):
    """Message is shown to the user as is."""


def _vnd(x: int) -> str:
    return f"{x:,} ₫".replace(",", ".")


def attach_discount(receipt: Receipt, item: int, amount: int) -> Receipt:
    """``amount`` of the bill's discount taken off line ``item``."""
    if not 0 <= item < len(receipt.items):
        raise DiscountError("không có dòng này")
    line = receipt.items[item]
    if not 0 < amount <= receipt.discount:
        raise DiscountError(f"giảm giá trên hóa đơn còn {_vnd(receipt.discount)}, không gắn được {_vnd(amount)}")
    if amount > line.amount:
        raise DiscountError(f"món này chỉ {_vnd(line.amount)}, ít hơn số giảm {_vnd(amount)}")
    return _move(receipt, item, amount)


def detach_discount(receipt: Receipt, item: int, amount: int) -> Receipt:
    """Undo ``attach_discount(receipt, item, amount)``."""
    if not 0 <= item < len(receipt.items) or amount <= 0:
        raise DiscountError("không có dòng này")
    return _move(receipt, item, -amount)


def _move(receipt: Receipt, item: int, amount: int) -> Receipt:
    items = [it.model_copy() for it in receipt.items]
    items[item] = items[item].model_copy(update={"amount": items[item].amount - amount})
    update = {"items": items, "discount": receipt.discount - amount}
    if receipt.subtotal is not None:
        update["subtotal"] = receipt.subtotal - amount
    return Receipt.model_validate(receipt.model_copy(update=update).model_dump())
