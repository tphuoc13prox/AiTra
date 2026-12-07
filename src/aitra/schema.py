"""Data contract shared by the receipt reader, the split parser and the calculator.

    photo ──reader──▶ Receipt ──check──▶ Receipt (user-fixed) ─┐
    sentence + Receipt.items ──parser──▶ SplitInstruction ─────┴─calculator──▶ SplitResult

Rules (see docs/adr/0002-output-schema.md):
- Money is integer VND (đồng). No floats for printed amounts.
- The parser refers to items by 0-based index into ``Receipt.items``, never by name.
- Neither model does arithmetic: the reader copies printed numbers, the calculator computes.
- Changes to this file go through the main (coordinator) session and bump SCHEMA_VERSION.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

SCHEMA_VERSION = "0.1"


class LineItem(BaseModel):
    """One printed line of the receipt."""

    name: str = Field(min_length=1, description="Item name exactly as printed (Vietnamese or English).")
    quantity: float = Field(1, gt=0, description="Printed quantity; fractional for weighed items.")
    unit_price: int | None = Field(None, ge=0, description="Printed unit price in VND, if printed.")
    amount: int = Field(ge=0, description="Printed line total in VND.")


class Receipt(BaseModel):
    """What the receipt reader outputs: printed values only, nothing computed."""

    schema_version: str = SCHEMA_VERSION
    merchant: str | None = None
    items: list[LineItem] = Field(min_length=1)
    subtotal: int | None = Field(None, ge=0, description="Printed subtotal, if printed.")
    discount: int = Field(0, ge=0, description="Total discount as a positive number subtracted from the bill.")
    service_fee: int = Field(0, ge=0, description="Printed service charge in VND.")
    vat: int = Field(0, ge=0, description="Printed VAT amount in VND.")
    vat_included: bool = Field(
        False, description="True when item prices already include VAT (the VAT line is informational)."
    )
    total: int = Field(ge=0, description="Printed amount to pay in VND.")


class Assignment(BaseModel):
    """Who shares one receipt line. Equal split unless weights are given."""

    item: int = Field(ge=0, description="0-based index into Receipt.items.")
    people: list[str] = Field(min_length=1)
    weights: list[float] | None = Field(
        None, description="Relative shares, same length as people (e.g. 2 beers vs 1 beer)."
    )

    @model_validator(mode="after")
    def _weights_match_people(self) -> "Assignment":
        if self.weights is not None:
            if len(self.weights) != len(self.people):
                raise ValueError("weights must have the same length as people")
            if any(w <= 0 for w in self.weights):
                raise ValueError("weights must be positive")
        return self


class Treat(BaseModel):
    """'X bao' rules: payer covers other people's shares."""

    payer: str
    covers: list[str] | None = Field(None, description="People whose shares the payer covers; None = everyone.")
    items: list[int] | None = Field(None, description="Only these item indices; None = their whole share.")


class SplitInstruction(BaseModel):
    """What the split parser outputs from the sentence and the item list."""

    schema_version: str = SCHEMA_VERSION
    people: list[str] = Field(min_length=1, description="Everyone at the table, as named in the sentence.")
    assignments: list[Assignment] = Field(default_factory=list)
    default_people: list[str] | None = Field(
        None, description="Who shares items not in assignments; None = everyone in people."
    )
    treats: list[Treat] = Field(default_factory=list)

    @model_validator(mode="after")
    def _names_known(self) -> "SplitInstruction":
        known = set(self.people)
        named = [p for a in self.assignments for p in a.people]
        named += self.default_people or []
        for t in self.treats:
            named.append(t.payer)
            named += t.covers or []
        unknown = sorted(set(named) - known)
        if unknown:
            raise ValueError(f"names not in people: {unknown}")
        return self


class PersonShare(BaseModel):
    person: str
    items: int = Field(description="Share of item amounts, VND.")
    discount: int = Field(description="Share of the discount (subtracted), VND.")
    service_fee: int
    vat: int
    exact: float = Field(description="Unrounded amount owed, VND.")
    amount: int = Field(description="Amount owed, rounded to 1,000 VND.")


class SplitResult(BaseModel):
    """What the calculator outputs."""

    schema_version: str = SCHEMA_VERSION
    shares: list[PersonShare]
    total: int = Field(description="Receipt total the shares add up to before rounding.")
    rounding_diff: int = Field(description="sum(amount) - total, from rounding to 1,000 VND.")
