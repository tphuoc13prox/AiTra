"""Sample one receipt: its exact `Receipt` label plus the layout choices the renderer needs.

Arithmetic convention (the one `arithmetic_errors` checks):
    item.amount = round_half_up(quantity * unit_price)
    subtotal    = sum(item.amount)                       (when printed)
    discount    = round(subtotal * pct, step)             applied first
    service_fee = round((subtotal - discount) * pct, step)
    vat (added) = round((subtotal - discount + service_fee) * rate, step)
    (round(x, step): half up to a multiple of step = 1, 100 or 1,000 đồng, chosen per receipt)
    vat (incl.) = informational: the VAT contained in that base, not added
    total       = subtotal - discount + service_fee + (0 if vat_included else vat)
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from fractions import Fraction

from aitra.schema import LineItem, Receipt

from .catalog import Catalog

PAPERS_MM = (58, 80)
VAT_MODES = ("none", "added", "included", "included_noline")


def round_half_up(x: Fraction | float | int) -> int:
    """Round a non-negative amount to whole đồng, halves up (exact: floats go through Fraction)."""
    return math.floor(Fraction(x) + Fraction(1, 2))


def round_step(x: Fraction | float | int, step: int) -> int:
    """Round half up to a multiple of ``step`` đồng."""
    return round_half_up(Fraction(x) / step) * step


@dataclass
class Layout:
    paper_mm: int
    font: str
    font_px: int
    num_format: str  # dot | comma | plain
    currency_suffix: str  # appended to the totals block amounts
    item_style: str  # columns | two_line
    show_header_row: bool
    name_case: str  # upper | title | sentence
    separator: str
    labels: dict[str, str]
    merchant_upper: bool
    title: str | None
    date_line: str
    table_line: str | None
    footer: str | None
    vat_mode: str
    vat_rate: int
    discount_pct: int
    service_pct: int
    show_subtotal: bool
    english_items: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _case(name: str, mode: str) -> str:
    if mode == "upper":
        return name.upper()
    if mode == "title":
        return " ".join(w[:1].upper() + w[1:].lower() for w in name.split(" "))
    return name[:1].upper() + name[1:].lower()


def _weighted(rng: random.Random, choices: dict):
    keys = list(choices)
    return rng.choices(keys, weights=[choices[k] for k in keys], k=1)[0]


def _quantity(rng: random.Random) -> float:
    q = _weighted(rng, {1: 70, 2: 15, 3: 6, 4: 3, 5: 1, 6: 1, 0.5: 1.5, 1.5: 1.5, 2.5: 1})
    return float(q)


def sample_receipt(rng: random.Random, catalog: Catalog, field_labels: dict, fonts: list[str]) -> tuple[Receipt, Layout]:
    paper = rng.choice(PAPERS_MM)
    show_unit = rng.random() < 0.6
    item_style = "columns" if (paper == 80 or not show_unit) and rng.random() < 0.6 else "two_line"
    name_case = _weighted(rng, {"upper": 40, "sentence": 40, "title": 20})

    labels = {k: rng.choice(v) for k, v in field_labels.items() if not k.startswith("_") and isinstance(v, list)}

    # Items: names and prices from the catalogue only.
    n_items = _weighted(rng, {1: 3, 2: 8, 3: 12, 4: 14, 5: 14, 6: 12, 7: 10, 8: 8, 9: 6, 10: 5, 11: 4, 12: 4})
    english_ok = [n for n in catalog.names if n in catalog.english]
    items: list[LineItem] = []
    english_items = 0
    for vi_name in rng.sample(catalog.names, n_items):
        name = vi_name
        if english_ok and rng.random() < 0.12:
            vi_name = rng.choice(english_ok)
            name = catalog.english[vi_name]
            english_items += 1
        unit = catalog.price_for(vi_name, rng)
        qty = _quantity(rng)
        amount = round_half_up(Fraction(qty) * unit)
        items.append(
            LineItem(name=_case(name, name_case), quantity=qty, unit_price=unit if show_unit else None, amount=amount)
        )

    subtotal = sum(it.amount for it in items)
    step = _weighted(rng, {1: 60, 100: 15, 1000: 25})
    discount_pct = _weighted(rng, {0: 78, 5: 6, 10: 8, 15: 3, 20: 3, 30: 2})
    discount = round_step(Fraction(subtotal * discount_pct, 100), step)
    service_pct = _weighted(rng, {0: 75, 5: 20, 10: 5})
    service_fee = round_step(Fraction((subtotal - discount) * service_pct, 100), step)
    vat_mode = _weighted(rng, {"none": 30, "added": 40, "included": 20, "included_noline": 10})
    vat_rate = rng.choice((8, 10))
    base = subtotal - discount + service_fee
    if vat_mode == "added":
        vat = round_step(Fraction(base * vat_rate, 100), step)
    elif vat_mode == "included":
        vat = round_step(base - Fraction(base * 100, 100 + vat_rate), step)
    else:
        vat = 0
    vat_included = vat_mode in ("included", "included_noline")
    total = base + (0 if vat_included else vat)
    # A subtotal line is always printed when anything is applied after it.
    show_subtotal = discount > 0 or service_fee > 0 or vat_mode == "added" or rng.random() < 0.5

    merchant = None
    if catalog.short_words and rng.random() < 0.9:
        word = _case(rng.choice(catalog.short_words), "title")
        merchant = labels["merchant_patterns"].replace("{w}", word)
    merchant_upper = rng.random() < 0.5
    if merchant and merchant_upper:
        merchant = merchant.upper()

    receipt = Receipt(
        merchant=merchant,
        items=items,
        subtotal=subtotal if show_subtotal else None,
        discount=discount,
        service_fee=service_fee,
        vat=vat,
        vat_included=vat_included,
        total=total,
    )

    when = datetime(2025, 1, 1) + timedelta(minutes=rng.randrange(0, 2 * 365 * 24 * 60))
    date_fmt = rng.choice(("%d/%m/%Y %H:%M", "%d-%m-%Y %H:%M:%S", "%d/%m/%y %H:%M"))
    date_line = when.strftime(date_fmt)
    if rng.random() < 0.6:
        date_line = f"{labels['date']}: {date_line}"
    layout = Layout(
        paper_mm=paper,
        font=rng.choice(fonts),
        font_px=rng.choice((18, 20, 22)) if paper == 58 else rng.choice((20, 22, 24, 26)),
        num_format=_weighted(rng, {"dot": 55, "comma": 35, "plain": 10}),
        currency_suffix=_weighted(rng, {"": 60, "đ": 25, " VND": 15}),
        item_style=item_style,
        show_header_row=rng.random() < 0.7,
        name_case=name_case,
        separator=rng.choice("-=.*_"),
        labels=labels,
        merchant_upper=merchant_upper,
        title=labels["title"] if rng.random() < 0.7 else None,
        date_line=date_line,
        table_line=f"{labels['table']} {rng.randint(1, 40)}" if rng.random() < 0.6 else None,
        footer=labels["footer"] if rng.random() < 0.7 else None,
        vat_mode=vat_mode,
        vat_rate=vat_rate,
        discount_pct=discount_pct,
        service_pct=service_pct,
        show_subtotal=show_subtotal,
        english_items=english_items,
        extra={"rounding_step": step},
    )
    return receipt, layout


def arithmetic_errors(r: Receipt) -> list[str]:
    """Empty when the receipt follows the convention in this module's docstring."""
    errors = []
    for i, it in enumerate(r.items):
        if it.unit_price is not None and it.amount != round_half_up(Fraction(it.quantity) * it.unit_price):
            errors.append(f"item {i}: {it.quantity} x {it.unit_price} != {it.amount}")
    items_sum = sum(it.amount for it in r.items)
    if r.subtotal is not None and r.subtotal != items_sum:
        errors.append(f"subtotal {r.subtotal} != sum of items {items_sum}")
    expected = items_sum - r.discount + r.service_fee + (0 if r.vat_included else r.vat)
    if r.total != expected:
        errors.append(f"total {r.total} != {expected}")
    return errors
