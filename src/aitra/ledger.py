"""Several bills, who paid for them, and who owes whom ("sổ chi tiêu").

Pure functions over whole VND, on top of ``aitra.calc.split``; no model and no I/O.

Each ``Bill`` carries the rounded share per person (``SplitResult.shares[].amount``, what the app
shows for that bill) and the payments made to the merchant. Transfers are money people already
handed each other. For every person

    balance = paid to merchants + transfers sent - transfers received - shares

A positive balance is owed to the person, a negative one is owed by them.

Rounding (docs/adr/0006-ledger-rounding.md)
-------------------------------------------
Shares of a bill add up to its total rounded to 1,000 VND (ADR-0005), payments to the total itself.
``bill_credits`` therefore rounds the payments of a bill to 1,000 VND with the same largest-remainder
rule and the same target, so each bill adds exactly 0 to the sum of balances and the settle-up agrees
with the amounts shown per bill. Transfers count to the đồng, as entered.

Invariants (tested): balances sum to 0; after ``settle_up`` every balance is 0; it uses at most
n - 1 transfers for n people with a non-zero balance.
"""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction

from pydantic import BaseModel, Field, field_validator, model_validator

from aitra.calc import largest_remainder, round_half_up

PAYMENT_TOLERANCE = 500
"""VND. Payments match a bill within its own rounding to 1,000 (a cashier who takes 567,000 for 567,400)."""


class LedgerError(ValueError):
    """The ledger cannot be computed (merge loop, shares that do not add up, ...)."""


def clean_name(name: str) -> str:
    """NFC, single spaces. Names that are equal after this are the same person; nothing else is."""
    return " ".join(unicodedata.normalize("NFC", name).split())


class _Named(BaseModel):
    @field_validator("person", "sender", "receiver", check_fields=False)
    @classmethod
    def _clean(cls, v: str) -> str:
        v = clean_name(v)
        if not v:
            raise ValueError("empty name")
        return v


class Payment(_Named):
    """Money one person gave the merchant for one bill."""

    person: str
    amount: int = Field(gt=0)


class Transfer(_Named):
    """Money ``sender`` gave (or should give) ``receiver``."""

    sender: str
    receiver: str
    amount: int = Field(gt=0)

    @model_validator(mode="after")
    def _two_people(self) -> "Transfer":
        if self.sender == self.receiver:
            raise ValueError("sender and receiver are the same person")
        return self


class Bill(BaseModel):
    label: str
    total: int = Field(ge=0, description="Printed total, VND.")
    shares: dict[str, int] = Field(description="Rounded amount owed per person; sums to total rounded to 1,000.")
    payments: list[Payment] = Field(default_factory=list)


class BillStatus(BaseModel):
    label: str
    total: int
    paid: int
    gap: int = Field(description="total - paid: positive = not fully paid, negative = paid too much.")
    ok: bool
    shares: dict[str, int] = Field(description="Per person after merging names.")


class PersonBalance(BaseModel):
    person: str
    share: int
    paid: int = Field(description="Paid to merchants, as entered.")
    credited: int = Field(description="Payments after rounding to 1,000 VND per bill; used in the balance.")
    sent: int
    received: int
    balance: int


class LedgerResult(BaseModel):
    people: list[str]
    bills: list[BillStatus]
    ok: bool = Field(description="Every bill's payments match its total.")
    balances: list[PersonBalance] | None = Field(None, description="None until every bill is ok.")
    settle_up: list[Transfer] | None = None


def resolve_merges(merges: Mapping[str, str]) -> dict[str, str]:
    """{merged name: final name}, following chains (A into B, B into C)."""
    direct = {clean_name(a): clean_name(b) for a, b in merges.items()}
    direct = {a: b for a, b in direct.items() if a != b}
    out = {}
    for start in direct:
        seen, cur = {start}, direct[start]
        while cur in direct:
            if cur in seen:
                raise LedgerError(f"names are merged in a circle: {sorted(seen)}")
            seen.add(cur)
            cur = direct[cur]
        out[start] = cur
    return out


def payments_match(total: int, paid: int) -> bool:
    return abs(total - paid) <= PAYMENT_TOLERANCE


def bill_credits(total: int, paid: Mapping[str, int]) -> dict[str, int]:
    """Payments of one bill rounded to 1,000 VND so that they sum to the rounded total.

    Same rule as the shares (largest remainder, ADR-0005), so each credit is within 1,000 VND of
    what was paid, and the sum always reaches the target when ``payments_match``.
    """
    if not payments_match(total, sum(paid.values())):
        raise LedgerError(f"payments add up to {sum(paid.values())}, the bill is {total}")
    if not paid:
        return {}
    return largest_remainder({p: Fraction(v) for p, v in paid.items()}, round_half_up(total))


def settle_up(balances: Mapping[str, int]) -> list[Transfer]:
    """Transfers that bring every balance to 0: the largest debtor pays the largest creditor, repeat.

    Each transfer clears at least one person and the last one clears two, so there are at most n - 1.
    Not always the minimum possible number (that problem is NP-hard). Ties go by name.
    """
    if sum(balances.values()) != 0:
        raise LedgerError(f"balances add up to {sum(balances.values())}, not 0")
    left = {p: b for p, b in balances.items() if b}
    out = []
    while left:
        debtor = min(left, key=lambda p: (left[p], p))
        creditor = min(left, key=lambda p: (-left[p], p))
        amount = min(-left[debtor], left[creditor])
        out.append(Transfer(sender=debtor, receiver=creditor, amount=amount))
        left[debtor] += amount
        left[creditor] -= amount
        left = {p: b for p, b in left.items() if b}
    return out


def _sum_by_name(pairs: Iterable[tuple[str, int]], merged: Mapping[str, str]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for name, amount in pairs:
        name = clean_name(name)
        out[merged.get(name, name)] += amount
    return dict(out)


def compute(bills: Sequence[Bill], transfers: Sequence[Transfer] = (),
            merges: Mapping[str, str] | None = None) -> LedgerResult:
    """Balances and settle-up for a session. Balances stay ``None`` while some bill's payments do not
    match its total, because the sum would not be 0 and any transfer list would be wrong."""
    merged = resolve_merges(merges or {})
    statuses, shares_by_bill, paid_by_bill = [], [], []
    for b in bills:
        if sum(b.shares.values()) != round_half_up(b.total):
            raise LedgerError(f"shares of {b.label!r} add up to {sum(b.shares.values())}, not {round_half_up(b.total)}")
        shares = _sum_by_name(b.shares.items(), merged)
        paid = _sum_by_name(((p.person, p.amount) for p in b.payments), merged)
        total_paid = sum(paid.values())
        shares_by_bill.append(shares)
        paid_by_bill.append(paid)
        statuses.append(BillStatus(label=b.label, total=b.total, paid=total_paid, gap=b.total - total_paid,
                                   ok=payments_match(b.total, total_paid), shares=shares))
    sent = _sum_by_name(((t.sender, t.amount) for t in transfers), merged)
    received = _sum_by_name(((t.receiver, t.amount) for t in transfers), merged)
    people = list(dict.fromkeys(p for d in (*shares_by_bill, *paid_by_bill, sent, received) for p in d))
    result = LedgerResult(people=people, bills=statuses, ok=all(s.ok for s in statuses))
    if not result.ok:
        return result

    credits = [bill_credits(b.total, paid) for b, paid in zip(bills, paid_by_bill)]
    rows = []
    for p in people:
        share = sum(d.get(p, 0) for d in shares_by_bill)
        credited = sum(d.get(p, 0) for d in credits)
        s, r = sent.get(p, 0), received.get(p, 0)
        rows.append(PersonBalance(person=p, share=share, paid=sum(d.get(p, 0) for d in paid_by_bill),
                                  credited=credited, sent=s, received=r, balance=credited + s - r - share))
    result.balances = rows
    result.settle_up = settle_up({r.person: r.balance for r in rows})
    return result
