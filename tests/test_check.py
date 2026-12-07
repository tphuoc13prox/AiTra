import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aitra.check import apply_fix, check, line_expected, ocr_plausible
from aitra.schema import LineItem, Receipt


@pytest.fixture
def lau():
    """Consistent bill: 530k items, -30k discount, +25k service (5 %), +42k VAT (8 %) = 567k."""
    return Receipt(
        items=[
            LineItem(name="Lẩu Thái hải sản", amount=350_000),
            LineItem(name="Bia Tiger", quantity=6, unit_price=25_000, amount=150_000),
            LineItem(name="Nước ngọt", quantity=2, unit_price=15_000, amount=30_000),
        ],
        subtotal=530_000,
        discount=30_000,
        service_fee=25_000,
        vat=42_000,
        total=567_000,
    )


def with_item(receipt, i, **update):
    items = list(receipt.items)
    items[i] = items[i].model_copy(update=update)
    return receipt.model_copy(update={"items": items})


def top(result):
    s = result.suspects[0]
    return s.field, s.index, s.suggested


def test_consistent_bill_passes(lau):
    res = check(lau)
    assert res.ok and res.suspects == [] and res.line_warnings == []
    assert res.items_sum == 530_000 and res.computed_total == 567_000
    assert res.total_diff == 0 and res.subtotal_diff == 0


def test_restaurant_rounding_is_within_tolerance():
    r = Receipt(items=[LineItem(name="Gà nướng", amount=196_300)], total=196_000)
    assert check(r).ok
    assert not check(r, tolerance=0).ok


def test_misread_line_found_by_quantity_times_price(lau):
    bad = with_item(lau, 1, amount=180_000)  # 150.000 read as 180.000
    res = check(bad)
    assert not res.ok
    assert res.line_warnings == [1]
    assert top(res) == ("item", 1, 150_000)
    assert res.suspects[0].full_fix
    assert check(apply_fix(bad, res.suspects[0])).ok


def test_misread_digit_without_unit_price():
    bad = Receipt(
        items=[
            LineItem(name="Phở bò tái", amount=85_000),  # printed 65.000
            LineItem(name="Phở gà", amount=60_000),
            LineItem(name="Bún chả", amount=55_000),
            LineItem(name="Trà đá", amount=15_000),
        ],
        total=195_000,
    )
    res = check(bad)
    assert not res.ok and res.total_diff == -20_000
    fixes = [(s.field, s.index, s.suggested) for s in res.suspects]
    assert ("item", 0, 65_000) in fixes
    assert all(check(apply_fix(bad, s)).ok for s in res.suspects if s.full_fix)


def test_misread_subtotal(lau):
    bad = lau.model_copy(update={"subtotal": 580_000})
    res = check(bad)
    assert not res.ok and res.subtotal_diff == 50_000 and res.total_diff == 0
    assert top(res) == ("subtotal", None, 530_000)


def test_misread_total(lau):
    bad = lau.model_copy(update={"total": 561_000})
    res = check(bad)
    assert top(res) == ("total", None, 567_000)
    # Items agree with the printed subtotal, so no item line is blamed.
    assert all(s.field != "item" for s in res.suspects)


def test_vat_included_flag_wrong(lau):
    bad = lau.model_copy(update={"vat_included": True})
    assert top(check(bad)) == ("vat_included", None, False)


def test_missed_service_fee_line(lau):
    bad = lau.model_copy(update={"service_fee": 0})
    res = check(bad)
    assert top(res) == ("service_fee", None, 25_000)
    assert "5%" in res.suspects[0].reason


def test_missing_item_line(lau):
    bad = lau.model_copy(update={"items": lau.items[:2]})  # soft drinks line not read
    res = check(bad)
    fixes = [(s.field, s.suggested) for s in res.suspects]
    assert ("missing_item", 30_000) in fixes
    fixed = apply_fix(bad, next(s for s in res.suspects if s.field == "missing_item"))
    assert check(fixed).ok and len(fixed.items) == 3


def test_two_errors_give_partial_suspects(lau):
    bad = with_item(lau, 1, amount=180_000).model_copy(update={"total": 561_000})
    res = check(bad)
    assert not res.ok and res.suspects
    assert not any(s.full_fix for s in res.suspects)
    assert top(res) == ("item", 1, 150_000)
    # Fixing the top suspect leaves one problem, which the next check pins on the total.
    again = check(apply_fix(bad, res.suspects[0]))
    assert top(again) == ("total", None, 567_000)
    assert check(apply_fix(apply_fix(bad, res.suspects[0]), again.suspects[0])).ok


def test_line_warning_alone_does_not_fail(lau):
    odd = with_item(lau, 2, amount=30_000, unit_price=14_000)  # per-line discount, totals still agree
    res = check(odd)
    assert res.ok and res.line_warnings == [2]


def test_ocr_plausible():
    assert ocr_plausible(85_000, 65_000)  # one digit
    assert ocr_plausible(56_000, 65_000)  # swapped digits
    assert ocr_plausible(450_000, 45_000)  # extra digit
    assert ocr_plausible(45, 45_000)  # thousands separator lost
    assert not ocr_plausible(45_000, 45_000)
    assert not ocr_plausible(195_000, 215_000)


def test_line_expected_weighed_item():
    assert line_expected(LineItem(name="Cá lăng", quantity=0.35, unit_price=450_000, amount=157_500)) == 157_500
    assert line_expected(LineItem(name="Cơm", amount=10_000)) is None


# ---------------------------------------------------------------- property-based


@st.composite
def consistent_receipts(draw):
    n = draw(st.integers(1, 8))
    items = []
    for i in range(n):
        q = draw(st.integers(1, 6))
        price = draw(st.integers(5, 500)) * 1_000
        items.append(LineItem(name=f"Món {i}", quantity=q, unit_price=price, amount=q * price))
    s = sum(it.amount for it in items)
    discount = draw(st.integers(0, s // 2))
    fee = draw(st.integers(0, s // 10))
    vat = draw(st.integers(0, s // 10))
    vat_included = draw(st.booleans())
    total = s - discount + fee + (0 if vat_included else vat)
    subtotal = draw(st.sampled_from([None, s]))
    return Receipt(
        items=items, subtotal=subtotal, discount=discount, service_fee=fee, vat=vat,
        vat_included=vat_included, total=total,
    )


def corrupt_digit(draw, amount: int) -> int:
    """Change one digit at the thousands place or above (VND prices end in 000)."""
    s = str(amount)
    pos = draw(st.integers(0, len(s) - 4))
    digits = [d for d in "0123456789" if d != s[pos] and not (pos == 0 and d == "0")]
    return int(s[:pos] + draw(st.sampled_from(digits)) + s[pos + 1 :])


@settings(max_examples=300, deadline=None)
@given(consistent_receipts())
def test_consistent_receipts_pass(r):
    res = check(r)
    assert res.ok and not res.suspects and not res.line_warnings


@settings(max_examples=300, deadline=None)
@given(consistent_receipts(), st.data())
def test_one_misread_line_is_top_suspect(r, data):
    i = data.draw(st.integers(0, len(r.items) - 1))
    true_amount = r.items[i].amount
    bad = with_item(r, i, amount=corrupt_digit(data.draw, true_amount))
    res = check(bad)
    assert not res.ok
    assert top(res) == ("item", i, true_amount)
    assert check(apply_fix(bad, res.suspects[0])).ok


@settings(max_examples=300, deadline=None)
@given(consistent_receipts(), st.data())
def test_one_misread_line_without_unit_prices_is_listed(r, data):
    r = r.model_copy(update={"items": [it.model_copy(update={"unit_price": None}) for it in r.items]})
    i = data.draw(st.integers(0, len(r.items) - 1))
    true_amount = r.items[i].amount
    bad = with_item(r, i, amount=corrupt_digit(data.draw, true_amount))
    res = check(bad, max_suspects=100)
    assert not res.ok
    assert ("item", i, true_amount) in [(s.field, s.index, s.suggested) for s in res.suspects]
    for s in res.suspects:
        if s.full_fix:
            assert check(apply_fix(bad, s)).ok
