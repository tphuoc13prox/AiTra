import pytest
from pydantic import ValidationError

from aitra.provenance import config_hash, provenance
from aitra.schema import Assignment, LineItem, Receipt, SplitInstruction, Treat


def test_receipt_roundtrip():
    r = Receipt(
        items=[
            LineItem(name="Phở bò", amount=65000),
            LineItem(name="Trà đá", quantity=2, unit_price=5000, amount=10000),
        ],
        vat=6000,
        total=81000,
    )
    assert Receipt.model_validate_json(r.model_dump_json()) == r


def test_split_instruction_rejects_unknown_names():
    with pytest.raises(ValidationError):
        SplitInstruction(people=["Phước"], assignments=[Assignment(item=0, people=["Khôi"])])


def test_weights_must_match_people():
    with pytest.raises(ValidationError):
        Assignment(item=0, people=["Phước", "Khôi"], weights=[2])


def test_units_and_weights():
    a = Assignment(item=0, people=["Phước"], units=[2])
    assert a.units == [2] and a.weights is None
    with pytest.raises(ValidationError):
        Assignment(item=0, people=["Phước"], units=[2], weights=[1])
    with pytest.raises(ValidationError):
        Assignment(item=0, people=["Phước", "Khôi"], units=[2])
    with pytest.raises(ValidationError):
        Assignment(item=0, people=["Phước"], units=[0])


def test_treat_and_default_people():
    s = SplitInstruction(
        people=["Phước", "Khôi", "Nam"],
        assignments=[Assignment(item=0, people=["Phước"])],
        default_people=["Khôi", "Nam"],
        treats=[Treat(payer="Nam", covers=["Khôi"], items=[1])],
    )
    assert s.treats[0].payer == "Nam"


def test_provenance_fields():
    p = provenance({"lr": 2e-4}, seed=1207)
    assert p["seed"] == 1207 and p["config_hash"] == config_hash({"lr": 2e-4})
    assert set(p) >= {"commit", "dirty", "seed", "config_hash"}
