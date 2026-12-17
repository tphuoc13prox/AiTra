"""A discount that belongs to one line follows that line's people; one that does not is unchanged."""

import random

import pytest
from fastapi.testclient import TestClient

from aitra.app.interfaces import Engines
from aitra.app.main import create_app
from aitra.calc import round_half_up, split
from aitra.check import check
from aitra.receipt_edit import DiscountError, attach_discount, detach_discount
from aitra.schema import Assignment, LineItem, Receipt, SplitInstruction


def seven_eleven(subtotal=73_000) -> Receipt:
    """Like Phuoc's 15 Dec receipt: "mua 2 tặng 1" 15,000 on the chicken feet only."""
    items = [LineItem(name="Mì Goreng", quantity=1, unit_price=10_000, amount=10_000),
             LineItem(name="Mì Goreng cay", quantity=1, unit_price=10_000, amount=10_000),
             LineItem(name="Chân gà", quantity=3, unit_price=15_000, amount=45_000),
             LineItem(name="Nước suối", quantity=1, unit_price=8_000, amount=8_000)]
    return Receipt(items=items, subtotal=subtotal, discount=15_000, total=58_000)


SENTENCE = SplitInstruction(people=["Phước", "Anh"],
                            assignments=[Assignment(item=0, people=["Phước"]), Assignment(item=1, people=["Phước"])])


def amounts(r, instr=SENTENCE):
    return {s.person: s.amount for s in split(r, instr).shares}


def test_discount_on_one_line_goes_to_its_people():
    r = attach_discount(seven_eleven(), 2, 15_000)
    assert (r.items[2].amount, r.discount, r.subtotal, r.total) == (30_000, 0, 58_000, 58_000) and check(r).ok
    # Phước: 20,000 + half of 38,000; Anh: half of 38,000 (no share of the noodles' "discount")
    assert amounts(r) == {"Phước": 39_000, "Anh": 19_000}
    # spread by amount over every line, as before: the noodles got part of the chicken feet's discount
    assert amounts(seven_eleven()) == {"Phước": 37_000, "Anh": 21_000}


def test_unattached_discount_is_exactly_as_before():
    r = seven_eleven()
    back = detach_discount(attach_discount(r, 2, 15_000), 2, 15_000)
    assert back == r and split(back, SENTENCE) == split(r, SENTENCE)


def test_part_of_the_discount_and_the_rest_on_the_bill():
    r = attach_discount(seven_eleven(), 2, 5_000)
    assert (r.items[2].amount, r.discount, r.subtotal) == (40_000, 10_000, 68_000) and check(r).ok


@pytest.mark.parametrize("item, amount", [(9, 1_000), (2, 0), (2, 16_000), (3, 9_000)])
def test_impossible_attachments_are_refused(item, amount):
    with pytest.raises(DiscountError):
        attach_discount(seven_eleven(subtotal=None) if amount == 9_000 else seven_eleven(), item, amount)


def test_random_bills_still_add_up():
    rng = random.Random(1215)
    for _ in range(300):
        n = rng.randint(1, 6)
        items = [LineItem(name=f"m{i}", quantity=rng.randint(1, 4), amount=rng.randrange(1, 300) * 1_000) for i in range(n)]
        s = sum(i.amount for i in items)
        disc = rng.randrange(0, s // 2 + 1, 500)
        fee = rng.choice([0, s // 20])
        r = Receipt(items=items, subtotal=rng.choice([s, None]), discount=disc, service_fee=fee, total=s - disc + fee)
        line = rng.randrange(n)
        amount = min(disc, items[line].amount)
        if amount <= 0:
            continue
        moved = attach_discount(r, line, rng.randint(1, amount))
        people = ["A", "B", "C"][: rng.randint(1, 3)]
        instr = SplitInstruction(people=people, assignments=[Assignment(item=line, people=people[:1])])
        res = split(moved, instr)
        assert check(moved).ok and moved.total == r.total
        assert sum(x.amount for x in res.shares) == round_half_up(r.total)


def test_endpoint():
    client = TestClient(create_app())
    r = seven_eleven().model_dump()
    moved = client.post("/api/discount", json={"receipt": r, "item": 2, "amount": 15_000}).json()
    assert moved["items"][2]["amount"] == 30_000 and moved["discount"] == 0
    back = client.post("/api/discount", json={"receipt": moved, "item": 2, "amount": 15_000, "detach": True}).json()
    assert back == Receipt.model_validate(r).model_dump(mode="json")
    bad = client.post("/api/discount", json={"receipt": r, "item": 3, "amount": 15_000})
    assert bad.status_code == 422 and "giảm giá" in bad.json()["detail"]
