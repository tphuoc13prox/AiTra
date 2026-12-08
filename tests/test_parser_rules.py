"""Keyword-rule parser tests. Sentences here are test fixtures, never training data."""

import pytest

from aitra.parser import ParseError, parse_split
from aitra.parser.canonical import canonical, exact_match, item_accuracy
from aitra.parser.rules import is_drink
from aitra.schema import Assignment, LineItem, SplitInstruction, Treat

PHO = ["Phở bò tái", "Trà đá", "Cơm tấm sườn", "Coca"]
NHAU = ["Bia Tiger", "Mực nướng", "Lẩu thái", "Nước suối", "Khoai tây chiên"]


def _check(sentence, items, expected: SplitInstruction):
    got = parse_split(sentence, items)
    assert exact_match(got, expected, len(items)), (got.model_dump(), expected.model_dump())


def test_brief_example():
    _check(
        "Phước phở bò + trà đá, Khôi cơm tấm, nước ngọt chia đều",
        PHO,
        SplitInstruction(
            people=["Phước", "Khôi"],
            assignments=[
                Assignment(item=0, people=["Phước"]),
                Assignment(item=1, people=["Phước"]),
                Assignment(item=2, people=["Khôi"]),
                Assignment(item=3, people=["Phước", "Khôi"]),
            ],
        ),
    )


def test_weights_with_ellipsis():
    _check(
        "Phước 2 bia, Nam 1, mực chia đều",
        NHAU,
        SplitInstruction(
            people=["Phước", "Nam"],
            assignments=[Assignment(item=0, people=["Phước", "Nam"], weights=[2, 1])],
        ),
    )


def test_weights_with_units_and_number_words():
    _check(
        "Phước hai lon bia, Nam một lon bia",
        NHAU,
        SplitInstruction(
            people=["Phước", "Nam"],
            assignments=[Assignment(item=0, people=["Phước", "Nam"], weights=[2, 1])],
        ),
    )


def test_treat_whole_bill():
    _check(
        "Phước, Khôi, Nam đi nhậu, Nam bao",
        NHAU,
        SplitInstruction(people=["Phước", "Khôi", "Nam"], treats=[Treat(payer="Nam")]),
    )


def test_treat_drinks_with_loanword():
    _check(
        "Lẩu chia đều Phước Khôi Nam, Nam bao drink",
        NHAU,
        SplitInstruction(people=["Phước", "Khôi", "Nam"], treats=[Treat(payer="Nam", items=[0, 3])]),
    )


def test_pays_for_someone():
    _check(
        "Phước phở bò, Khôi cơm tấm, Phước trả phần Khôi",
        PHO,
        SplitInstruction(
            people=["Phước", "Khôi"],
            assignments=[Assignment(item=0, people=["Phước"]), Assignment(item=2, people=["Khôi"])],
            treats=[Treat(payer="Phước", covers=["Khôi"])],
        ),
    )


def test_rest_to_subset():
    _check(
        "Phước mực nướng, còn lại Khôi với Nam chia",
        NHAU,
        SplitInstruction(
            people=["Phước", "Khôi", "Nam"],
            assignments=[Assignment(item=1, people=["Phước"])],
            default_people=["Khôi", "Nam"],
        ),
    )


def test_group_shares_an_item():
    _check(
        "Phước với Nam chia lẩu, Khôi khoai tây chiên, share đều phần còn lại",
        NHAU,
        SplitInstruction(
            people=["Phước", "Nam", "Khôi"],
            assignments=[Assignment(item=2, people=["Phước", "Nam"]), Assignment(item=4, people=["Khôi"])],
        ),
    )


def test_exclusion():
    _check(
        "Phước, Khôi, Nam chia đều, bia trừ Khôi",
        NHAU,
        SplitInstruction(people=["Phước", "Khôi", "Nam"], assignments=[Assignment(item=0, people=["Phước", "Nam"])]),
    )


def test_no_comma_segments():
    _check(
        "Phước phở bò Khôi cơm tấm",
        PHO,
        SplitInstruction(
            people=["Phước", "Khôi"],
            assignments=[Assignment(item=0, people=["Phước"]), Assignment(item=2, people=["Khôi"])],
        ),
    )


def test_carry_owner_to_next_clause():
    _check(
        "Phước phở bò, trà đá, Khôi cơm tấm",
        PHO,
        SplitInstruction(
            people=["Phước", "Khôi"],
            assignments=[
                Assignment(item=0, people=["Phước"]),
                Assignment(item=1, people=["Phước"]),
                Assignment(item=2, people=["Khôi"]),
            ],
        ),
    )


def test_unaccented_receipt_and_kinship_prefix():
    items = ["PHO BO TAI", "TRA DA", "COM TAM SUON"]
    _check(
        "anh Nam phở bò, chị Lan cơm tấm, trà đá chia đều",
        items,
        SplitInstruction(
            people=["Nam", "Lan"],
            assignments=[Assignment(item=0, people=["Nam"]), Assignment(item=2, people=["Lan"])],
        ),
    )


def test_accent_disambiguates_tra():
    # "trả" (pay) must not match the item "Trà đá".
    got = parse_split("Khôi trả hết", PHO)
    assert got.treats == [Treat(payer="Khôi")]
    assert got.assignments == []


def test_name_not_confused_with_accented_item():
    got = parse_split("Nam nấm xào, Lan bò lúc lắc", ["Nấm xào", "Bò lúc lắc"])
    assert exact_match(
        got,
        SplitInstruction(
            people=["Nam", "Lan"],
            assignments=[Assignment(item=0, people=["Nam"]), Assignment(item=1, people=["Lan"])],
        ),
        2,
    )


def test_all_lowercase_sentence():
    got = parse_split("phuoc pho bo, khoi com tam", PHO)
    assert [a.item for a in got.assignments] == [0, 2]
    assert canonical(got, 4)["people"] == frozenset({"khoi", "phuoc"})


def test_self_pronoun():
    got = parse_split("Tui cơm tấm, Khôi phở bò, tui bao trà đá", PHO)
    assert "Tôi" in got.people
    assert got.treats == [Treat(payer="Tôi", items=[1])]


def test_head_count_placeholders():
    got = parse_split("chia đều 4 người", PHO)
    assert got.people == ["Người 1", "Người 2", "Người 3", "Người 4"]


def test_no_people_raises():
    with pytest.raises(ParseError):
        parse_split("chia đều", PHO)


def test_accepts_line_items():
    items = [LineItem(name="Phở bò", amount=65000), LineItem(name="Trà đá", amount=5000)]
    got = parse_split("Phước phở bò, Khôi trà đá", items)
    assert [a.item for a in got.assignments] == [0, 1]


def test_is_drink():
    assert is_drink("Trà đá") and is_drink("BIA SAIGON") and is_drink("Cà phê sữa")
    assert not is_drink("Cá kho tộ") and not is_drink("Phở bò") and not is_drink("Gỏi sứa")


def test_canonical_equivalences():
    a = SplitInstruction(people=["Phước", "Khôi"], assignments=[Assignment(item=0, people=["Phước", "Khôi"])])
    b = SplitInstruction(people=["phước", "khôi"])
    assert exact_match(a, b, 2)
    c = SplitInstruction(
        people=["Phước", "Khôi"], assignments=[Assignment(item=0, people=["Phước", "Khôi"], weights=[2, 2])]
    )
    assert exact_match(a, c, 2)
    d = SplitInstruction(people=["Phước", "Khôi"], treats=[Treat(payer="Khôi")])
    e = SplitInstruction(people=["Phước", "Khôi"], treats=[Treat(payer="Khôi", covers=["Phước"], items=[0, 1])])
    assert exact_match(d, e, 2)
    f = SplitInstruction(people=["Phước", "Khôi"], assignments=[Assignment(item=1, people=["Phước"])])
    assert not exact_match(a, f, 2)
    assert item_accuracy(f, a, 2) == 0.5


def test_unaccented_name_like_filler():
    got = parse_split("Hoa 1 coca, Minh 2", ["Tra da", "Coca"])
    assert exact_match(
        got, SplitInstruction(people=["Hoa", "Minh"], assignments=[Assignment(item=1, people=["Hoa", "Minh"], weights=[1, 2])]), 2
    )


def test_units_when_count_below_quantity():
    items = [LineItem(name="Bia Tiger", quantity=3, amount=60000), LineItem(name="Mực nướng", amount=120000)]
    got = parse_split("Phước 2 bia, còn lại chia đều Phước Khôi Nam", items)
    a = got.assignments[0]
    assert a.units == [2] and a.weights is None
    q = [3, 1]
    gold = SplitInstruction(people=["Phước", "Khôi", "Nam"], assignments=[Assignment(item=0, people=["Phước"], units=[2])])
    assert exact_match(got, gold, 2, q)
    # 2 of 3 to Phước + the last one shared by all three
    shares = dict(canonical(gold, 2, q)["shares"][0])
    assert shares["phước"] == pytest.approx(2 / 3 + 1 / 9)


def test_counts_covering_the_line_equal_weights():
    items = [LineItem(name="Bia Tiger", quantity=3, amount=60000)]
    got = parse_split("Phước 2 bia, Nam 1", items)
    as_weights = SplitInstruction(people=["Phước", "Nam"], assignments=[Assignment(item=0, people=["Phước", "Nam"], weights=[2, 1])])
    as_units = SplitInstruction(people=["Phước", "Nam"], assignments=[Assignment(item=0, people=["Phước", "Nam"], units=[2, 1])])
    assert exact_match(got, as_weights, 1, [3]) and exact_match(got, as_units, 1, [3])
    got5 = parse_split("Phước 2 bia, Nam 1", [LineItem(name="Bia Tiger", quantity=5, amount=100000)])
    assert got5.assignments[0].units == [2, 1]
    assert not exact_match(got5, as_weights, 1, [5])


def test_count_on_line_without_quantity_means_the_line():
    # Item names only: every line counts as quantity 1, so "Phước 2 bia" is Phước's whole line.
    got = parse_split("Phước 2 bia, Nam mực", NHAU)
    assert got.assignments[0] == Assignment(item=0, people=["Phước"])


def test_mid_name_word_loses_to_capitalized_name():
    # "Hoa" at clause start must be a person, not the middle word of "Hồng trà hoa hồng".
    items = ["Hồng trà hoa hồng", "Bánh xào chảo"]
    got = parse_split("Hoa với Tuấn chia đều", items)
    assert got.people == ["Hoa", "Tuấn"] and got.assignments == []
    got = parse_split("Tuấn bánh xào, Hoa trà hoa hồng", items)
    assert exact_match(
        got,
        SplitInstruction(
            people=["Tuấn", "Hoa"],
            assignments=[Assignment(item=1, people=["Tuấn"]), Assignment(item=0, people=["Hoa"])],
        ),
        2,
    )


def test_mid_name_word_loses_to_keyword():
    # "nước" is a drink category here, not the middle of "MỰC CHIÊN NƯỚC MẮM".
    items = ["MỰC CHIÊN NƯỚC MẮM", "YAOURT ĐÁ"]
    got = parse_split("Phước mực chiên, Nam bao nước", items)
    assert exact_match(
        got,
        SplitInstruction(
            people=["Phước", "Nam"],
            assignments=[Assignment(item=0, people=["Phước"])],
            treats=[Treat(payer="Nam", items=[1])],
        ),
        2,
    )


def test_lowercase_mid_name_word_still_matches():
    # Without a competing keyword or name, a brand word inside the name still finds the item.
    got = parse_split("Phước 2 tiger, Nam 1", ["Bia Tiger", "Mực nướng"])
    assert got.assignments == [Assignment(item=0, people=["Phước", "Nam"], weights=[2, 1])]


# --- canonical form delegates to S5's official aitra.eval.metrics (ADR-0003 §7) ---------------


def test_canonical_is_s5_official_form():
    from aitra.eval.metrics import canonical_split, score_split

    pred = SplitInstruction(people=["Phước", "Nam"], assignments=[Assignment(item=0, people=["Phước"])])
    gold = SplitInstruction(people=["PHƯỚC", "nam"], assignments=[Assignment(item=0, people=["PHƯỚC"])])
    assert canonical(pred, 2) == canonical_split(pred, [1, 1])
    assert exact_match(pred, gold, 2) == bool(score_split(pred, gold, [1, 1])["exact"]) is True


def test_anonymous_people_match_up_to_relabeling():
    pred = SplitInstruction(people=["Người 1", "Người 2"], assignments=[Assignment(item=0, people=["Người 2"])])
    gold = SplitInstruction(people=["Nguoi 1", "người2"], assignments=[Assignment(item=0, people=["Nguoi 1"])])
    assert exact_match(pred, gold, 2)


def test_no_printed_quantity_is_one():
    from aitra.parser.canonical import NonCanonical

    units = SplitInstruction(people=["Phước", "Nam"], assignments=[Assignment(item=0, people=["Phước", "Nam"], units=[2, 1])])
    weights = SplitInstruction(people=["Phước", "Nam"], assignments=[Assignment(item=0, people=["Phước", "Nam"], weights=[2, 1])])
    assert exact_match(units, weights, 1, [3])  # 2 + 1 of 3: the same split
    assert not exact_match(units, weights, 1, [5])  # 2 + 1 of 5, the rest shared
    with pytest.raises(NonCanonical):  # no quantity = 1, and 3 units do not fit
        canonical(units, 1)
    assert canonical(weights, 1) == canonical(weights, 1, [None]) == canonical(weights, 1, [1])


def test_unresolvable_prediction_is_a_miss():
    from aitra.parser.canonical import NonCanonical

    gold = SplitInstruction(people=["Phước", "Nam"])
    bad = SplitInstruction(people=["Phước", "Nam"], assignments=[Assignment(item=3, people=["Phước"])])
    assert not exact_match(bad, gold, 2)
    with pytest.raises(NonCanonical):
        canonical(SplitInstruction(people=["Phước"], default_people=[]), 1)
    with pytest.raises(NonCanonical):  # 4 units on a line of 3
        canonical(SplitInstruction(people=["Phước"], assignments=[Assignment(item=0, people=["Phước"], units=[4])]), 1, [3])
