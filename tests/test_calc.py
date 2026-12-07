from fractions import Fraction

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from aitra.calc import (
    SplitError,
    exact_shares,
    item_matrix,
    largest_remainder,
    round_half_up,
    split,
)
from aitra.schema import Assignment, LineItem, Receipt, SplitInstruction, Treat

P, K, N, L = "Phước", "Khôi", "Nam", "Linh"


def amounts(result):
    return {s.person: s.amount for s in result.shares}


# ---------------------------------------------------------------- hand-made bills


@pytest.fixture
def quan_pho():
    """Phở bò for Phước, phở gà for Khôi, bún chả for Nam, 3 trà đá shared."""
    return Receipt(
        merchant="Quán phở",
        items=[
            LineItem(name="Phở bò tái", amount=65_000),
            LineItem(name="Phở gà", amount=60_000),
            LineItem(name="Bún chả", amount=55_000),
            LineItem(name="Trà đá", quantity=3, unit_price=5_000, amount=15_000),
        ],
        total=195_000,
    )


@pytest.fixture
def pho_split():
    return SplitInstruction(
        people=[P, K, N],
        assignments=[
            Assignment(item=0, people=[P]),
            Assignment(item=1, people=[K]),
            Assignment(item=2, people=[N]),
        ],
    )


@pytest.fixture
def quan_lau():
    """Lẩu for 4, 6 Tiger beers (Nam 3, Khôi 2, Phước 1), 2 soft drinks for Linh.
    Discount 30k, service 5 %, VAT 8 % on top."""
    return Receipt(
        merchant="Lẩu Thái",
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


@pytest.fixture
def lau_split():
    return SplitInstruction(
        people=[P, K, N, L],
        assignments=[
            Assignment(item=1, people=[N, K, P], weights=[3, 2, 1]),
            Assignment(item=2, people=[L]),
        ],
    )


def test_equal_split_of_shared_items(quan_pho, pho_split):
    r = split(quan_pho, pho_split)
    assert amounts(r) == {P: 70_000, K: 65_000, N: 60_000}
    assert r.total == 195_000 and r.rounding_diff == 0


def test_weights_and_pro_rata_adjustments(quan_lau, lau_split):
    item_share = {P: 112_500, K: 137_500, N: 162_500, L: 117_500}
    exact = exact_shares(quan_lau, lau_split)
    assert exact == {p: Fraction(s * 567_000, 530_000) for p, s in item_share.items()}
    assert sum(exact.values()) == 567_000

    r = split(quan_lau, lau_split)
    assert amounts(r) == {P: 120_000, K: 147_000, N: 174_000, L: 126_000}
    assert r.rounding_diff == 0
    by = {s.person: s for s in r.shares}
    assert {p: by[p].items for p in by} == item_share
    assert sum(s.discount for s in r.shares) == 30_000
    assert sum(s.service_fee for s in r.shares) == 25_000
    assert sum(s.vat for s in r.shares) == 42_000
    assert by[N].exact == pytest.approx(173_844.34, abs=0.01)


def test_vat_included_is_not_added_again():
    receipt = Receipt(
        items=[LineItem(name="Cơm gà", amount=45_000), LineItem(name="Cơm sườn", amount=50_000)],
        vat=7_037,
        vat_included=True,
        total=95_000,
    )
    instr = SplitInstruction(
        people=[P, K], assignments=[Assignment(item=0, people=[P]), Assignment(item=1, people=[K])]
    )
    r = split(receipt, instr)
    assert amounts(r) == {P: 45_000, K: 50_000}
    assert all(s.vat == 0 for s in r.shares)


def test_vat_not_included_is_added():
    receipt = Receipt(
        items=[LineItem(name="Cơm gà", amount=45_000), LineItem(name="Cơm sườn", amount=55_000)],
        vat=8_000,
        total=108_000,
    )
    instr = SplitInstruction(
        people=[P, K], assignments=[Assignment(item=0, people=[P]), Assignment(item=1, people=[K])]
    )
    r = split(receipt, instr)
    assert exact_shares(receipt, instr) == {P: 48_600, K: 59_400}
    assert {s.person: s.vat for s in r.shares} == {P: 3_600, K: 4_400}
    assert amounts(r) == {P: 49_000, K: 59_000}


def test_default_people_cover_unassigned_items():
    receipt = Receipt(
        items=[LineItem(name="Lẩu bò", amount=300_000), LineItem(name="Trà đá", quantity=3, amount=15_000)],
        total=315_000,
    )
    instr = SplitInstruction(
        people=[P, K, N],
        assignments=[Assignment(item=1, people=[P, K, N])],
        default_people=[P, K],  # "Nam chỉ uống trà đá"
    )
    assert amounts(split(receipt, instr)) == {P: 155_000, K: 155_000, N: 5_000}


def test_treat_whole_bill(quan_pho, pho_split):
    instr = pho_split.model_copy(update={"treats": [Treat(payer=N)]})  # "Nam bao hết"
    assert amounts(split(quan_pho, instr)) == {P: 0, K: 0, N: 195_000}


def test_treat_one_person(quan_pho, pho_split):
    instr = pho_split.model_copy(update={"treats": [Treat(payer=K, covers=[N])]})  # "Khôi bao Nam"
    assert amounts(split(quan_pho, instr)) == {P: 70_000, K: 125_000, N: 0}


def test_treat_only_listed_items(quan_lau, lau_split):
    instr = lau_split.model_copy(update={"treats": [Treat(payer=P, items=[1])]})  # "Phước bao bia"
    item_share = {P: 237_500, K: 87_500, N: 87_500, L: 117_500}
    assert exact_shares(quan_lau, instr) == {p: Fraction(s * 567_000, 530_000) for p, s in item_share.items()}


def test_treats_apply_in_order(quan_pho, pho_split):
    # Khôi covers Nam, then Phước covers Khôi (who now carries Nam's share too).
    instr = pho_split.model_copy(update={"treats": [Treat(payer=K, covers=[N]), Treat(payer=P, covers=[K])]})
    assert amounts(split(quan_pho, instr)) == {P: 195_000, K: 0, N: 0}


def test_person_with_nothing_is_listed_with_zero(quan_pho):
    instr = SplitInstruction(
        people=[P, K, N, L],
        assignments=[Assignment(item=i, people=[P, K]) for i in range(4)],
    )
    r = split(quan_pho, instr)
    assert [s.person for s in r.shares] == [P, K, N, L]
    # 97,500 each: equal remainders, the extra 1,000 goes to the alphabetically first name.
    assert amounts(r) == {P: 97_000, K: 98_000, N: 0, L: 0}


def test_decimal_weights():
    receipt = Receipt(items=[LineItem(name="Bia Sài Gòn", quantity=4, amount=80_000)], total=80_000)
    instr = SplitInstruction(people=[P, K], assignments=[Assignment(item=0, people=[P, K], weights=[0.5, 1.5])])
    assert exact_shares(receipt, instr) == {P: 20_000, K: 60_000}


def test_units_rest_goes_to_default_people():
    # "Phước 2 bia" on a line of 3 beers; the third beer is shared by everyone.
    receipt = Receipt(items=[LineItem(name="Bia Tiger", quantity=3, unit_price=25_000, amount=75_000)], total=75_000)
    instr = SplitInstruction(people=[P, K, N], assignments=[Assignment(item=0, people=[P], units=[2])])
    exact = exact_shares(receipt, instr)
    assert exact == {P: Fraction(175_000, 3), K: Fraction(25_000, 3), N: Fraction(25_000, 3)}
    restricted = instr.model_copy(update={"default_people": [N]})
    assert exact_shares(receipt, restricted) == {P: 50_000, K: 0, N: 25_000}


def test_units_cover_whole_line():
    receipt = Receipt(items=[LineItem(name="Bia Sài Gòn", quantity=4, amount=80_000)], total=80_000)
    instr = SplitInstruction(
        people=[P, K, N], assignments=[Assignment(item=0, people=[P, K], units=[3, 1])], default_people=[]
    )
    assert exact_shares(receipt, instr) == {P: 60_000, K: 20_000, N: 0}


def test_units_fractional_quantity_is_exact():
    # Weighed fish: 0.3 kg line, Phước eats 0.1 kg, the rest is shared by Khôi and Nam.
    receipt = Receipt(items=[LineItem(name="Cá lăng", quantity=0.3, unit_price=450_000, amount=135_000)], total=135_000)
    instr = SplitInstruction(
        people=[P, K, N], assignments=[Assignment(item=0, people=[P], units=[0.1])], default_people=[K, N]
    )
    assert exact_shares(receipt, instr) == {P: 45_000, K: 45_000, N: 45_000}


def test_units_more_than_quantity_raise():
    receipt = Receipt(items=[LineItem(name="Bia Tiger", quantity=3, amount=75_000)], total=75_000)
    instr = SplitInstruction(people=[P, K], assignments=[Assignment(item=0, people=[P, K], units=[2, 2])])
    with pytest.raises(SplitError, match="more than the quantity"):
        split(receipt, instr)


def test_units_rest_with_empty_default_raises():
    receipt = Receipt(items=[LineItem(name="Bia Tiger", quantity=3, amount=75_000)], total=75_000)
    instr = SplitInstruction(
        people=[P, K], assignments=[Assignment(item=0, people=[P], units=[2])], default_people=[]
    )
    with pytest.raises(SplitError, match="nobody pays"):
        split(receipt, instr)


def test_printed_total_is_conserved_when_restaurant_rounds():
    receipt = Receipt(
        items=[LineItem(name="Gà nướng", amount=196_300)],
        total=196_000,  # restaurant dropped the 300
    )
    instr = SplitInstruction(people=[P, K])
    assert sum(exact_shares(receipt, instr).values()) == 196_000
    assert amounts(split(receipt, instr)) == {K: 98_000, P: 98_000}


def test_rounding_policies_on_three_way_split():
    receipt = Receipt(items=[LineItem(name="Bánh xèo", amount=100_000)], total=100_000)
    instr = SplitInstruction(people=[P, K, N])
    lr = split(receipt, instr)
    assert amounts(lr) == {K: 34_000, N: 33_000, P: 33_000}
    assert lr.rounding_diff == 0
    near = split(receipt, instr, rounding="nearest")
    assert amounts(near) == {K: 33_000, N: 33_000, P: 33_000}
    assert near.rounding_diff == -1_000


def test_round_half_up_and_largest_remainder():
    assert round_half_up(1_234_500) == 1_235_000
    assert round_half_up(Fraction(2_499_999, 2)) == 1_250_000
    assert round_half_up(1_234_499) == 1_234_000
    assert largest_remainder({"a": Fraction(500), "b": Fraction(500)}, 1_000) == {"a": 1_000, "b": 0}


@pytest.mark.parametrize(
    "instr, msg",
    [
        (SplitInstruction(people=[P], assignments=[Assignment(item=9, people=[P])]), "item 9"),
        (
            SplitInstruction(people=[P], assignments=[Assignment(item=0, people=[P]), Assignment(item=0, people=[P])]),
            "more than once",
        ),
        (SplitInstruction(people=[P], default_people=[]), "nobody pays"),
        (SplitInstruction(people=[P, K], treats=[Treat(payer=P, items=[7])]), "items [7]"),
    ],
)
def test_bad_instructions_raise(quan_pho, instr, msg):
    with pytest.raises(SplitError, match=msg.replace("[", r"\[").replace("]", r"\]")):
        split(quan_pho, instr)


def test_unknown_rounding_policy(quan_pho, pho_split):
    with pytest.raises(ValueError):
        split(quan_pho, pho_split, rounding="up")


def test_all_zero_items():
    free = Receipt(items=[LineItem(name="Trà đá", amount=0)], total=0)
    assert amounts(split(free, SplitInstruction(people=[P, K]))) == {P: 0, K: 0}
    with pytest.raises(SplitError):
        split(free.model_copy(update={"total": 10_000}), SplitInstruction(people=[P]))


# ---------------------------------------------------------------- property-based

NAMES = ["Phước", "Khôi", "Nam", "Linh", "Huy", "Trang", "Minh", "Thảo"]


@st.composite
def bills(draw, with_treats=True):
    n = draw(st.integers(1, 8))
    item_amounts = draw(st.lists(st.integers(0, 4_000).map(lambda k: k * 500), min_size=n, max_size=n))
    quantities = draw(st.lists(st.integers(1, 6), min_size=n, max_size=n))
    assume(sum(item_amounts) > 0)
    s = sum(item_amounts)
    discount = draw(st.integers(0, s))
    fee = draw(st.integers(0, s // 5))
    vat = draw(st.integers(0, s // 5))
    vat_included = draw(st.booleans())
    computed = s - discount + fee + (0 if vat_included else vat)
    total = draw(st.one_of(st.just(computed), st.integers(max(0, computed - 2_000), computed + 2_000)))
    receipt = Receipt(
        items=[LineItem(name=f"Món {i}", quantity=q, amount=a) for i, (a, q) in enumerate(zip(item_amounts, quantities))],
        discount=discount,
        service_fee=fee,
        vat=vat,
        vat_included=vat_included,
        total=total,
    )

    people = draw(st.lists(st.sampled_from(NAMES), min_size=1, max_size=6, unique=True))
    who = st.lists(st.sampled_from(people), min_size=1, max_size=len(people), unique=True)
    assignments = []
    for i in draw(st.lists(st.integers(0, n - 1), unique=True, max_size=n)):
        ppl = draw(who)
        kind = draw(st.sampled_from(["equal", "weights", "units"]))
        weights = units = None
        if kind == "weights":
            weights = draw(st.lists(st.sampled_from([0.5, 1, 1.5, 2, 3]), min_size=len(ppl), max_size=len(ppl)))
        elif kind == "units" and len(ppl) <= quantities[i]:
            units = draw(st.lists(st.integers(1, quantities[i]), min_size=len(ppl), max_size=len(ppl)))
            units = units if sum(units) <= quantities[i] else [1] * len(ppl)
        assignments.append(Assignment(item=i, people=ppl, weights=weights, units=units))
    default = draw(st.none() | who)
    treats = []
    if with_treats:
        for _ in range(draw(st.integers(0, 2))):
            treats.append(
                Treat(
                    payer=draw(st.sampled_from(people)),
                    covers=draw(st.none() | who),
                    items=draw(st.none() | st.lists(st.integers(0, n - 1), min_size=1, unique=True)),
                )
            )
    instr = SplitInstruction(people=people, assignments=assignments, default_people=default, treats=treats)
    return receipt, instr


@settings(max_examples=300, deadline=None)
@given(bills())
def test_money_is_conserved(bill):
    receipt, instr = bill
    exact = exact_shares(receipt, instr)
    assert sum(exact.values()) == receipt.total
    assert all(v >= 0 for v in exact.values())

    matrix = item_matrix(receipt, instr)
    for i, item in enumerate(receipt.items):
        assert sum(row[i] for row in matrix.values()) == item.amount

    r = split(receipt, instr)
    assert r.total == receipt.total
    assert sum(s.amount for s in r.shares) == round_half_up(receipt.total)
    assert abs(r.rounding_diff) <= 500
    for s in r.shares:
        assert s.amount % 1_000 == 0 and s.amount >= 0
        assert abs(s.amount - exact[s.person]) < 1_000
    assert sum(s.items for s in r.shares) == sum(it.amount for it in receipt.items)
    assert sum(s.discount for s in r.shares) == receipt.discount
    assert sum(s.service_fee for s in r.shares) == receipt.service_fee
    assert sum(s.vat for s in r.shares) == (0 if receipt.vat_included else receipt.vat)

    near = split(receipt, instr, rounding="nearest")
    assert abs(near.rounding_diff) <= 500 * len(near.shares)
    for s in near.shares:
        assert abs(s.amount - exact[s.person]) <= 500


@settings(max_examples=300, deadline=None)
@given(bills(), st.data())
def test_invariant_to_person_order(bill, data):
    receipt, instr = bill
    perm = lambda xs: data.draw(st.permutations(xs))  # noqa: E731
    shuffled_assignments = []
    for a in perm(instr.assignments):
        ones = [1.0] * len(a.people)
        triples = perm(list(zip(a.people, a.weights or ones, a.units or ones)))
        shuffled_assignments.append(
            Assignment(
                item=a.item,
                people=[p for p, _, _ in triples],
                weights=None if a.weights is None else [w for _, w, _ in triples],
                units=None if a.units is None else [u for _, _, u in triples],
            )
        )
    shuffled = SplitInstruction(
        people=perm(instr.people),
        assignments=shuffled_assignments,
        default_people=None if instr.default_people is None else perm(instr.default_people),
        treats=[t.model_copy(update={"covers": None if t.covers is None else perm(t.covers)}) for t in instr.treats],
    )
    assert exact_shares(receipt, shuffled) == exact_shares(receipt, instr)
    assert amounts(split(receipt, shuffled)) == amounts(split(receipt, instr))


@settings(max_examples=300, deadline=None)
@given(bills(with_treats=False), st.data())
def test_treat_moves_covered_shares_to_payer(bill, data):
    receipt, instr = bill
    payer = data.draw(st.sampled_from(instr.people))
    covers = data.draw(st.none() | st.lists(st.sampled_from(instr.people), min_size=1, unique=True))
    covered = [p for p in (instr.people if covers is None else covers) if p != payer]
    before = exact_shares(receipt, instr)

    # Whole share.
    after = exact_shares(receipt, instr.model_copy(update={"treats": [Treat(payer=payer, covers=covers)]}))
    assert after[payer] == before[payer] + sum(before[c] for c in covered)
    for p in instr.people:
        if p in covered:
            assert after[p] == 0
        elif p != payer:
            assert after[p] == before[p]

    # Only some items.
    n = len(receipt.items)
    items = data.draw(st.lists(st.integers(0, n - 1), min_size=1, unique=True))
    treat = Treat(payer=payer, covers=covers, items=items)
    m_before = item_matrix(receipt, instr)
    m_after = item_matrix(receipt, instr.model_copy(update={"treats": [treat]}))
    for i in range(n):
        for p in instr.people:
            if i in items and p in covered:
                assert m_after[p][i] == 0
            elif i in items and p == payer:
                assert m_after[p][i] == m_before[p][i] + sum(m_before[c][i] for c in covered)
            else:
                assert m_after[p][i] == m_before[p][i]
    after_items = exact_shares(receipt, instr.model_copy(update={"treats": [treat]}))
    assert sum(after_items.values()) == receipt.total
