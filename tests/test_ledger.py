"""Multi-bill ledger: hand-computed cases, then properties over random ledgers."""

import unicodedata

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from aitra.calc import round_half_up, split
from aitra.ledger import Bill, LedgerError, Payment, Transfer, bill_credits, compute, resolve_merges, settle_up
from aitra.schema import LineItem, Receipt, SplitInstruction


def pay(**kw):
    return [Payment(person=p, amount=a) for p, a in kw.items()]


def tr(s, r, a):
    return Transfer(sender=s, receiver=r, amount=a)


def moves(result):
    return [(t.sender, t.receiver, t.amount) for t in result.settle_up]


def balances(result):
    return {r.person: r.balance for r in result.balances}


# ------------------------------------------------------------------ by hand


def test_two_bills_several_payers_and_a_transfer():
    # Dinner 600k, 200k each: An paid 500k, Bình 100k. Coffee 90k for An and Chi: Chi paid.
    bills = [
        Bill(label="Tối", total=600_000, shares={"An": 200_000, "Bình": 200_000, "Chi": 200_000},
             payments=pay(An=500_000, Bình=100_000)),
        Bill(label="Cà phê", total=90_000, shares={"An": 45_000, "Chi": 45_000}, payments=pay(Chi=90_000)),
    ]
    r = compute(bills)
    # An +500-245 = +255; Bình +100-200 = -100; Chi +90-245 = -155
    assert balances(r) == {"An": 255_000, "Bình": -100_000, "Chi": -155_000}
    assert moves(r) == [("Chi", "An", 155_000), ("Bình", "An", 100_000)]
    # Chi already gave An 100k
    r = compute(bills, [tr("Chi", "An", 100_000)])
    assert balances(r) == {"An": 155_000, "Bình": -100_000, "Chi": -55_000}
    assert moves(r) == [("Bình", "An", 100_000), ("Chi", "An", 55_000)]


def test_settle_up_agrees_with_the_amounts_shown_on_the_bill():
    receipt = Receipt(items=[LineItem(name="Bánh xèo", amount=100_000)], total=100_000)
    res = split(receipt, SplitInstruction(people=["Phước", "Khôi", "Nam"]))
    shares = {s.person: s.amount for s in res.shares}  # Khôi 34k, the others 33k
    r = compute([Bill(label="b", total=100_000, shares=shares, payments=pay(Phước=100_000))])
    assert moves(r) == [("Khôi", "Phước", 34_000), ("Nam", "Phước", 33_000)]


def test_odd_total_is_rounded_once_for_shares_and_payments():
    b = Bill(label="b", total=567_400, shares={"A": 284_000, "B": 283_000}, payments=pay(A=500_000, B=67_400))
    r = compute([b])
    assert [(x.paid, x.credited) for x in r.balances] == [(500_000, 500_000), (67_400, 67_000)]
    assert balances(r) == {"A": 216_000, "B": -216_000}


@pytest.mark.parametrize("paid, ok", [(567_400, True), (567_000, True), (566_900, True), (567_900, True),
                                      (566_899, False), (567_901, False), (0, False)])
def test_payments_must_match_the_bill(paid, ok):
    b = Bill(label="b", total=567_400, shares={"A": 567_000}, payments=pay(A=paid) if paid else [])
    r = compute([b])
    assert r.ok is ok and r.bills[0].gap == 567_400 - paid
    assert (r.settle_up is not None) is ok and (r.balances is not None) is ok


def test_payer_who_did_not_eat():
    r = compute([Bill(label="b", total=50_000, shares={"A": 50_000}, payments=pay(Mẹ=50_000))])
    assert moves(r) == [("A", "Mẹ", 50_000)]


def test_names_match_exactly_or_by_manual_merge():
    nfd = unicodedata.normalize("NFD", "Phước")
    bills = [
        Bill(label="1", total=100_000, shares={"Phước": 50_000, "Nam": 50_000}, payments=pay(Nam=100_000)),
        Bill(label="2", total=100_000, shares={nfd: 50_000, "nam": 50_000}, payments=[Payment(person=" Phước ", amount=100_000)]),
    ]
    r = compute(bills)
    assert r.people == ["Phước", "Nam", "nam"]  # same letters = same person; a different case is not
    r = compute(bills, merges={"nam": "Nam"})
    assert r.people == ["Phước", "Nam"] and balances(r) == {"Phước": 0, "Nam": 0} and r.settle_up == []


def test_merging_two_people_of_one_bill_adds_their_shares():
    b = Bill(label="b", total=90_000, shares={"A": 30_000, "B": 30_000, "C": 30_000}, payments=pay(C=90_000))
    r = compute([b], [tr("A", "B", 10_000)], merges={"B": "A"})  # a transfer inside a merged pair cancels out
    assert balances(r) == {"A": -60_000, "C": 60_000}


def test_merge_chains_and_loops():
    assert resolve_merges({"a": "b", "b": "c", "d": "d"}) == {"a": "c", "b": "c"}
    for loop in ({"a": "b", "b": "a"}, {"x": "a", "a": "b", "b": "a"}):
        with pytest.raises(LedgerError):
            resolve_merges(loop)


def test_invalid_input():
    for bad in (lambda: Transfer(sender="A", receiver=" A", amount=1), lambda: Payment(person=" ", amount=1),
                lambda: Payment(person="A", amount=0), lambda: Transfer(sender="A", receiver="B", amount=-5)):
        with pytest.raises(ValidationError):
            bad()
    with pytest.raises(LedgerError):
        compute([Bill(label="b", total=100_000, shares={"A": 90_000})])
    with pytest.raises(LedgerError):
        settle_up({"A": 1})


def test_empty_ledger():
    r = compute([])
    assert r.ok and r.people == [] and r.balances == [] and r.settle_up == []


# ------------------------------------------------------------------ properties

NAMES = ["An", "Bình", "Chi", "Dũng", "Hà", "Khôi", "Lan"]


@st.composite
def bill(draw):
    people = draw(st.lists(st.sampled_from(NAMES), min_size=1, max_size=6, unique=True))
    total = draw(st.integers(1, 5_000_000))
    res = split(Receipt(items=[LineItem(name="x", amount=total)], total=total), SplitInstruction(people=people))
    paid = draw(st.integers(max(1, total - 500), total + 500))
    cuts = sorted(draw(st.lists(st.integers(1, paid), max_size=4, unique=True)) + [0, paid])
    parts = [b - a for a, b in zip(cuts, cuts[1:]) if b > a]
    payments = [Payment(person=draw(st.sampled_from(NAMES)), amount=a) for a in parts]
    return Bill(label="b", total=total, shares={s.person: s.amount for s in res.shares}, payments=payments)


transfer = st.tuples(st.sampled_from(NAMES), st.sampled_from(NAMES), st.integers(1, 2_000_000)).filter(
    lambda t: t[0] != t[1]).map(lambda t: tr(*t))
merges = st.dictionaries(st.sampled_from(NAMES[4:]), st.sampled_from(NAMES[:4]), max_size=3)


@settings(deadline=None)  # slow when the GPU jobs keep the laptop busy
@given(st.lists(bill(), max_size=5), st.lists(transfer, max_size=5), merges)
def test_random_ledgers_sum_to_zero_and_settle(bills, transfers, merge):
    r = compute(bills, transfers, merge)
    assert r.ok and not set(r.people) & set(merge)
    left = balances(r)
    assert sum(left.values()) == 0
    n = sum(1 for b in left.values() if b)
    assert len(r.settle_up) <= max(0, n - 1)
    for t in r.settle_up:
        left[t.sender] += t.amount
        left[t.receiver] -= t.amount
    assert not any(left.values())
    # the settle-up only asks debtors to pay and creditors to receive
    start = balances(r)
    assert all(start[t.sender] < 0 < start[t.receiver] for t in r.settle_up)


@given(st.dictionaries(st.sampled_from(NAMES), st.integers(1, 3_000_000), min_size=1), st.integers(-500, 500))
def test_credits_reach_the_rounded_total(paid, gap):
    total = max(0, sum(paid.values()) + gap)
    c = bill_credits(total, paid)
    assert sum(c.values()) == round_half_up(total)
    assert all(abs(c[p] - paid[p]) <= 1_000 and c[p] >= 0 for p in paid)


@given(st.lists(bill(), min_size=1, max_size=4), st.randoms())
def test_bill_order_does_not_matter(bills, rnd):
    shuffled = bills[:]
    rnd.shuffle(shuffled)
    assert balances(compute(bills)) == balances(compute(shuffled))


@given(st.lists(st.integers(-3_000_000, 3_000_000), min_size=1, max_size=6))
def test_settle_up_to_the_dong(values):
    b = dict(zip(NAMES, [*values, -sum(values)]))
    for t in settle_up(b):
        b[t.sender] += t.amount
        b[t.receiver] -= t.amount
    assert not any(b.values())
