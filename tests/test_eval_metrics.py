import numpy as np
import pytest

from aitra.eval import bootstrap as bs
from aitra.eval.metrics import (
    canonical_split, match_items, parse_amounts, parse_receipt, parse_split, score_bill,
    score_receipt, score_split,
)
from aitra.eval.normalize import norm_name, norm_name_nodiac, norm_person
from aitra.schema import Assignment, LineItem, Receipt, SplitInstruction, Treat


def R(*items, total=0):
    return Receipt(items=[LineItem(name=n, quantity=q, amount=a) for n, q, a in items], total=total)


# ---------------- normalization ----------------

def test_norm_name_keeps_diacritics_drops_punctuation():
    assert norm_name("  PHỞ BÒ   (tái)- ") == "phở bò tái"
    assert norm_name("Phở bò") != norm_name("Pho bo")
    # NFD input (decomposed) equals NFC input
    import unicodedata
    assert norm_name(unicodedata.normalize("NFD", "Gỏi cuốn")) == norm_name("Gỏi cuốn")


def test_norm_name_nodiac():
    assert norm_name_nodiac("Đậu hũ chiên") == "dau hu chien"
    assert norm_name_nodiac("Phở Bò") == norm_name_nodiac("pho bo")


def test_norm_person():
    assert norm_person(" Phước ") == norm_person("phước") != norm_person("Phuoc")


# ---------------- reader ----------------

def test_match_items_multiset_and_order():
    gold = [LineItem(name="Trà đá", quantity=1, amount=5000)] * 2 + [LineItem(name="Lẩu", amount=300000)]
    pred = [LineItem(name="lẩu", amount=300000), LineItem(name="Trà đá", amount=5000)]
    assert match_items(pred, gold) == 2  # one trà đá missing, order ignored


def test_match_items_variants():
    gold = [LineItem(name="Bò lúc lắc", quantity=1, amount=120000)]
    pred = [LineItem(name="Bo luc lac", quantity=1, amount=120000)]
    assert match_items(pred, gold, "strict") == 0
    assert match_items(pred, gold, "nodiac") == 1
    assert match_items(pred, gold, "money") == 1
    wrong_qty = [LineItem(name="Bò lúc lắc", quantity=2, amount=120000)]
    assert match_items(wrong_qty, gold, "strict") == 0 and match_items(wrong_qty, gold, "name") == 1


def test_fractional_quantity():
    gold = [LineItem(name="Cua", quantity=0.5, amount=400000)]
    assert match_items([LineItem(name="Cua", quantity=0.5000000001, amount=400000)], gold) == 1


def test_score_receipt_parse_failure():
    gold = R(("Phở", 1, 50000), total=50000)
    out = score_receipt(None, gold)
    assert out["parse_fail"] == 1 and out["strict_tp"] == 0 and out["strict_gold"] == 1 and out["total_match"] == 0


def test_score_receipt_unit_price():
    gold = Receipt(items=[LineItem(name="Bia", quantity=2, unit_price=20000, amount=40000)], total=40000)
    pred = Receipt(items=[LineItem(name="Bia", quantity=2, unit_price=2000, amount=40000)], total=40000)
    out = score_receipt(pred, gold)
    assert out["strict_tp"] == 1 and out["total_match"] == 1
    assert (out["unit_price_ok"], out["unit_price_n"]) == (0, 1)


def test_parse_receipt_formats():
    d = R(("Phở", 1, 50000), total=50000).model_dump()
    assert parse_receipt(d) is not None
    assert parse_receipt({"receipt": d}) is not None
    import json
    assert parse_receipt({"raw": json.dumps(d)}) is not None
    assert parse_receipt({"_raw": "not json"}) is None
    assert parse_receipt({"items": [], "total": 1}) is None  # fails validation (min_length=1)


# ---------------- parser ----------------

def test_exact_match_invariant_to_representation():
    gold = SplitInstruction(people=["Phước", "Khôi"], assignments=[Assignment(item=0, people=["Phước"])])
    # same meaning: explicit everyone on item 1, duplicated-weight format, case differences
    pred = SplitInstruction(
        people=["phước", "Khôi"],
        assignments=[Assignment(item=0, people=["phước"]),
                     Assignment(item=1, people=["Khôi", "phước"], weights=[3, 3])],
    )
    assert score_split(pred, gold, [1, 1])["exact"] == 1


def test_default_people_and_weights():
    gold = SplitInstruction(people=["A", "B", "C"], default_people=["A", "B"],
                            assignments=[Assignment(item=1, people=["A", "C"], weights=[2, 1])])
    same = SplitInstruction(people=["A", "B", "C"],
                            assignments=[Assignment(item=0, people=["A", "B"]),
                                         Assignment(item=1, people=["A", "C"], weights=[4, 2])])
    diff = SplitInstruction(people=["A", "B", "C"],
                            assignments=[Assignment(item=1, people=["A", "C"])])
    assert score_split(same, gold, [1, 1])["exact"] == 1
    r = score_split(diff, gold, [1, 1])
    assert r["exact"] == 0 and r["items_ok"] == 0 and r["people_ok"] == 1


def test_treat_canonical():
    people = ["A", "B", "C"]
    g = SplitInstruction(people=people, treats=[Treat(payer="A")])
    p = SplitInstruction(people=people, treats=[Treat(payer="A", covers=["A", "B", "C"], items=[0, 1])])
    assert score_split(p, g, [1, 1])["exact"] == 1
    p2 = SplitInstruction(people=people, treats=[Treat(payer="A", covers=["B"])])
    assert score_split(p2, g, [1, 1])["treats_ok"] == 0


def test_noncanonical_predictions_are_wrong():
    gold = SplitInstruction(people=["A"])
    out_of_range = SplitInstruction(people=["A"], assignments=[Assignment(item=5, people=["A"])])
    dup = SplitInstruction(people=["A"], assignments=[Assignment(item=0, people=["A"])] * 2)
    assert score_split(out_of_range, gold, [1, 1])["exact"] == 0
    assert score_split(dup, gold, [1, 1])["exact"] == 0
    assert score_split(None, gold, [1, 1])["parse_fail"] == 1
    assert parse_split({"people": ["A"], "assignments": [{"item": 0, "people": ["Z"]}]}) is None


def test_canonical_merges_repeated_names():
    s = SplitInstruction(people=["A", "B"], assignments=[Assignment(item=0, people=["A", "A", "B"])])
    shares = dict(canonical_split(s, [1])["shares"][0])
    assert shares == {"a": pytest.approx(2 / 3, abs=1e-9), "b": pytest.approx(1 / 3, abs=1e-9)}


# ---------------- end to end ----------------

def test_score_bill():
    gold = {"Phước": 150000, "Khôi": 100000}
    assert score_bill({"phước": 151000, "Khôi": 99000}, gold)["bill_ok"] == 1
    r = score_bill({"Phước": 152000, "Khôi": 100000}, gold)
    assert r["bill_ok"] == 0 and r["persons_within"] == 1 and r["abs_err_sum"] == 2000
    missing = score_bill({"Phước": 150000}, gold)
    assert missing["bill_ok"] == 0 and missing["abs_err_sum"] == 100000
    extra = score_bill({"Phước": 150000, "Khôi": 100000, "Nam": 5000}, gold)
    assert extra["bill_ok"] == 0 and extra["persons_n"] == 3
    assert score_bill(None, gold)["fail"] == 1


def test_parse_amounts():
    assert parse_amounts({"shares": [{"person": "A", "amount": 1000}]}) == {"a": 1000}
    assert parse_amounts({"amounts": {"A": 2000}, "latency_s": 3.1}) == {"a": 2000}
    assert parse_amounts({"error": "boom"}) is None


# ---------------- bootstrap ----------------

def test_micro_f1_point_estimate():
    stats = np.array([[1, 2, 2], [1, 1, 2]])  # tp, pred, gold -> P=2/3, R=1/2
    f = bs.micro_f1(0, 1, 2)(stats[None])[0]
    assert f == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))


def test_bootstrap_ci_contains_value_and_is_deterministic():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, size=(60, 1)).astype(float)
    a = bs.bootstrap_ci(x, bs.mean(0), B=2000, seed=1)
    b = bs.bootstrap_ci(x, bs.mean(0), B=2000, seed=1)
    assert a == b and a.ci_low <= a.value <= a.ci_high and a.n == 60


def test_paired_gain_detects_clear_improvement():
    base = np.zeros((50, 1))
    sys_ = np.ones((50, 1))
    sys_[:5] = 0  # 90% vs 0%
    g = bs.paired_gain_ci(sys_, base, bs.mean(0), B=2000)
    assert g.value == pytest.approx(0.9) and g.ci_low > 0


def test_paired_gain_no_difference_is_not_significant():
    x = np.array([[1.0], [0.0]] * 20)
    g = bs.paired_gain_ci(x, x.copy(), bs.mean(0), B=2000)
    assert g.value == 0 and g.ci_low == 0 and not g.ci_low > 0


def test_paired_gain_needs_same_units():
    with pytest.raises(ValueError):
        bs.paired_gain_ci(np.zeros((3, 1)), np.zeros((4, 1)), bs.mean(0))


# ---------------- parser: schema v0.2 units, empty defaults, conventions ----------------

def test_units_resolve_against_quantity():
    # "Phước 2 bia" on a line of 3 beers, nobody else named: the third beer goes to everyone
    s = SplitInstruction(people=["Phước", "Nam", "Khôi"],
                         assignments=[Assignment(item=0, people=["Phước"], units=[2])])
    shares = dict(canonical_split(s, [3])["shares"][0])
    assert shares == {"phước": pytest.approx(2 / 3 + 1 / 9), "nam": pytest.approx(1 / 9),
                      "khôi": pytest.approx(1 / 9)}
    # the same split written with weights over the whole line is an exact match
    w = SplitInstruction(people=["Phước", "Nam", "Khôi"],
                         assignments=[Assignment(item=0, people=["Phước", "Nam", "Khôi"], weights=[7, 1, 1])])
    assert score_split(w, s, [3])["exact"] == 1


def test_units_remainder_goes_to_default_people():
    s = SplitInstruction(people=["A", "B", "C"], default_people=["B"],
                         assignments=[Assignment(item=0, people=["A"], units=[1])])
    assert dict(canonical_split(s, [4])["shares"][0]) == {"a": 0.25, "b": 0.75}


def test_units_cover_whole_line_has_no_remainder():
    s = SplitInstruction(people=["A", "B", "C"],
                         assignments=[Assignment(item=0, people=["A", "B"], units=[2, 1])])
    assert dict(canonical_split(s, [3])["shares"][0]) == {"a": pytest.approx(2 / 3), "b": pytest.approx(1 / 3)}


def test_every_line_needs_a_quantity():
    s = SplitInstruction(people=["A", "B"], assignments=[Assignment(item=0, people=["A", "B"], units=[2, 1])])
    w = SplitInstruction(people=["A", "B"], assignments=[Assignment(item=0, people=["A", "B"], weights=[2, 1])])
    assert score_split(s, w, [3])["exact"] == 1  # units covering the line = weights
    with pytest.raises(ValueError, match="quantity"):
        canonical_split(s, [None])


def test_units_above_quantity_and_empty_default_are_wrong():
    from aitra.eval.metrics import NonCanonical
    too_many = SplitInstruction(people=["A", "B"], assignments=[Assignment(item=0, people=["A"], units=[4])])
    with pytest.raises(NonCanonical):
        canonical_split(too_many, [3])
    empty = SplitInstruction(people=["A", "B"], default_people=[])
    with pytest.raises(NonCanonical):
        canonical_split(empty, [1])
    gold = SplitInstruction(people=["A", "B"])
    assert score_split(empty, gold, [1])["exact"] == 0
    assert score_split(too_many, gold, [3])["exact"] == 0


def test_anonymous_people_match_up_to_relabeling():
    gold = SplitInstruction(people=["Người 1", "Người 2", "Người 3"],
                            assignments=[Assignment(item=0, people=["Người 1"])],
                            default_people=["Người 2", "Người 3"])
    pred = SplitInstruction(people=["Nguoi 1", "Nguoi 2", "Nguoi 3"],
                            assignments=[Assignment(item=0, people=["Nguoi 3"])],
                            default_people=["Nguoi 1", "Nguoi 2"])
    assert score_split(pred, gold, [1, 1])["exact"] == 1
    named = SplitInstruction(people=["A", "B", "C"], assignments=[Assignment(item=0, people=["A"])],
                             default_people=["B", "C"])
    assert score_split(named, gold, [1, 1])["exact"] == 0  # named people are not anonymous


def test_speaker_convention_is_literal():
    gold = SplitInstruction(people=["Tôi", "Nam"])
    assert score_split(SplitInstruction(people=["tôi", "Nam"]), gold, [1])["exact"] == 1
    assert score_split(SplitInstruction(people=["tui", "Nam"]), gold, [1])["exact"] == 0


def test_self_treat_is_dropped():
    g = SplitInstruction(people=["A", "B"])
    p = SplitInstruction(people=["A", "B"], treats=[Treat(payer="A", covers=["A"])])
    assert score_split(p, g, [1])["exact"] == 1
