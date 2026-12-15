"""Generator tests. The patterns, names and dishes below are TEST FIXTURES only: the generator
reads Phuoc's files, never these, so nothing here can reach training data."""

import random

import pytest

from aitra.data.splits.label_dsl import LabelError, parse_label
from aitra.data.splits.sample import SampleError, item_mention, sample_example
from aitra.data.splits.seeds import SeedError, parse_seeds
from aitra.data.splits.verify import check_invariants, rules_agree, verdict
from aitra.parser.canonical import exact_match
from aitra.parser.prompt import format_input, parse_json_output, target_json
from aitra.schema import Assignment, SplitInstruction, Treat

FIXTURE_SEEDS = """# test fixture
#joiners: + | với
deu\t{NGUOI} chia đều
rieng\t{A} {MON_A}, {B} {MON_B}, còn lại chia đều
con_lai\t{A} {MON_A}, còn lại {B} với {C} chia
sl\t{A} {SL_A} {MON}, {B} {SL_B}
sl_le\t{A} {SL_A} {MON}, còn lại chia đều {NGUOI}
nhom\t{A} với {B} chia {MON}, {C} {MON_C}
bao\t{A} bao
bao_mon\t{A} bao {MON}
bao_nuoc\t{A} bao nước
tra_phan\t{A} trả phần {B}
tru\t{MON} chia đều trừ {A}, {B} {MON_B}, {C} {MON_C}
"""
FIXTURE_NAMES = ["Phước", "Khôi", "Nam", "Lan", "Hoa", "Tuấn", "Vy", "Minh"]
FIXTURE_ITEMS = ["Phở bò tái", "Trà đá", "Cơm tấm sườn", "Coca", "Bia Tiger", "Mực nướng", "Lẩu thái", "Gỏi cuốn"]


def test_parse_seeds_and_validation():
    patterns, joiners = parse_seeds(FIXTURE_SEEDS)
    assert len(patterns) == 11 and joiners == ["+", "với"]
    assert patterns[0].id == "s01"
    with pytest.raises(SeedError):
        parse_seeds("#joiners: và\nkhongco\t{A} bao")  # unknown family
    with pytest.raises(SeedError):
        parse_seeds("#joiners: và\nsl\t{A} {SL_A} {MON}")  # needs two SL
    with pytest.raises(SeedError):
        parse_seeds("#joiners: và\ncon_lai\t{A} {MON_A}, còn lại chia")  # nobody shares the rest
    with pytest.raises(SeedError):
        parse_seeds("bao\t{A} bao")  # no joiners line


def test_item_mention_is_unique():
    rng = random.Random(0)
    items = ["Phở bò tái", "Phở gà", "Trà đá"]
    for _ in range(50):
        m = item_mention(rng, 0, items)
        assert m.startswith("phở bò")


def test_samples_are_valid_and_template_sentences_pass_invariants():
    patterns, joiners = parse_seeds(FIXTURE_SEEDS)
    rng = random.Random(1209)
    agree = n = 0
    families = set()
    while n < 300:
        items = rng.sample(FIXTURE_ITEMS, rng.randint(4, 8))
        try:
            ex = sample_example(rng, patterns, joiners, FIXTURE_NAMES, items)
        except SampleError:
            continue  # too few items for the pattern: the CLI resamples
        n += 1
        families.update(ex.families)
        assert ex.truth.people
        assert all(a.item < len(items) for a in ex.truth.assignments)
        inv = check_invariants(ex.sentence, ex)
        assert inv.ok, (ex.sentence, inv.reasons)
        agree += rules_agree(ex.sentence, ex)
    assert families == {p.family for p in patterns}
    # Rules should read most of their own-style template sentences; logged, loosely bounded.
    assert agree / n > 0.6


def test_family_semantics():
    patterns, joiners = parse_seeds("#joiners: +\nsl\t{A} {SL_A} {MON}, {B} {SL_B}")
    ex = sample_example(random.Random(3), patterns, joiners, ["Phước", "Nam"], ["Bia Tiger", "Mực nướng"])
    (a,) = [x for x in ex.truth.assignments]
    assert a.weights is not None and len(set(a.weights)) == 2


def test_verdict_paths():
    patterns, joiners = parse_seeds("#joiners: +\nbao_nuoc\t{A} bao nước")
    ex = sample_example(random.Random(5), patterns, joiners, ["Phước"], ["Phở bò", "Trà đá"])
    assert verdict(ex.sentence, ex) == "rules"
    assert verdict("Khôi bao nước", ex) == "reject"  # new name, lost person


def test_label_dsl():
    s = parse_label("nguoi=Phước,Khôi,Nam; 1=Phước; 2=Phước:2,Nam:1; con_lai=Khôi,Nam; bao=Nam(Khôi)[3]", 3)
    assert s == SplitInstruction(
        people=["Phước", "Khôi", "Nam"],
        assignments=[Assignment(item=0, people=["Phước"]), Assignment(item=1, people=["Phước", "Nam"], weights=[2, 1])],
        default_people=["Khôi", "Nam"],
        treats=[Treat(payer="Nam", covers=["Khôi"], items=[2])],
    )
    assert parse_label("1=Phước; 2=Khôi; bao=Khôi", 2).treats == [Treat(payer="Khôi")]
    assert parse_label("1=Phước:2; 2=Khôi", 2, [3, 1]).assignments[0].units == [2]
    assert parse_label("1=Phước:2,Khôi:1", 2, [3, 1]).assignments[0].weights == [2, 1]
    # no xN = quantity 1: a ratio of several people stays weights, one person's count is the line
    assert parse_label("1=Phước:2,Khôi:1", 2, [1, 1]).assignments[0].weights == [2, 1]
    assert parse_label("1=Phước:2", 2, [1, 1]).assignments[0] == Assignment(item=0, people=["Phước"])
    for bad in ["4=Phước", "1=Phước; 1=Khôi", "nguoi=Phước; 1=Khôi", "1=Phước:2,Khôi", "xx"]:
        with pytest.raises(LabelError):
            parse_label(bad, 3)


def test_prompt_roundtrip():
    instr = SplitInstruction(
        people=["Phước", "Nam"],
        assignments=[Assignment(item=0, people=["Phước", "Nam"], weights=[2, 1])],
        treats=[Treat(payer="Nam", items=[1])],
    )
    text = "```json\n" + target_json(instr) + "\n```"
    back = parse_json_output(text, 2)
    assert back is not None and exact_match(back, instr, 2)
    assert parse_json_output(target_json(instr), 1) is None  # item 1 out of range
    assert format_input("Phước 2 bia", ["Bia", "Mực"]).splitlines() == ["Món:", "0. Bia", "1. Mực", "Câu:", "Phước 2 bia"]


def test_labeled_tsv(tmp_path):
    from aitra.data.splits.labeled_tsv import check, load_labeled_tsv

    p = tmp_path / "t.tsv"
    p.write_text(
        "id\titems\tsentence\tlabel\n"
        "t1\tPhở bò | Trà đá x3\tPhước phở bò, Khôi 2 trà đá\t1=Phước; 2=Khôi:2\n",
        encoding="utf-8",
    )
    (row,) = load_labeled_tsv(p)
    assert row.items == ["Phở bò", "Trà đá"] and row.quantities == [1, 3]
    assert row.label.assignments[1].units == [2]
    assert check(p) == 0
    p.write_text("id\titems\tsentence\tlabel\nt1\tPhở bò\tx\t3=Phước\n", encoding="utf-8")
    assert check(p) == 1


def test_sl_le_units_with_free_and_fixed_quantities():
    from aitra.parser.canonical import canonical

    patterns, joiners = parse_seeds("#joiners: +\nsl_le\t{A} {SL_A} {MON}, còn lại chia đều {NGUOI}")
    rng = random.Random(11)
    for quantities in (None, [5.0, 1.0, 1.0]):
        ex = sample_example(rng, patterns, joiners, ["Phước", "Nam", "Lan"], ["Bia Tiger", "Mực nướng", "Lẩu thái"], quantities)
        (a,) = [x for x in ex.truth.assignments if x.units is not None]
        assert sum(a.units) < ex.quantities[a.item]
        share = dict(canonical(ex.truth, 3, ex.quantities)["shares"][a.item])
        assert len(share) == len(ex.truth.people)  # the rest of the line is shared by the table
        assert rules_agree(ex.sentence, ex), ex.sentence
    with pytest.raises(SampleError):
        sample_example(rng, patterns, joiners, ["Phước", "Nam"], ["Bia Tiger"], [1.0])


def test_sl_counts_cover_fixed_quantity():
    patterns, joiners = parse_seeds("#joiners: +\nsl\t{A} {SL_A} {MON}, {B} {SL_B}")
    for seed in range(20):
        ex = sample_example(random.Random(seed), patterns, joiners, ["Phước", "Nam"], ["Bia Tiger"], [4.0])
        (a,) = ex.truth.assignments
        assert a.units is None
        assert ex.quantities == [4.0]


def test_item_mention_never_ends_on_keyword_number_or_unit():
    rng = random.Random(0)
    items = ["BAO TỬ ẾCH XÀO SẢ ỚT", "NGAO HAI CỒI NƯỚNG MỠ HÀNH", "NƯỚC CAM ÉP", "MỰC CHIÊN"]
    for _ in range(200):
        assert item_mention(rng, 0, items) not in {"bao"}
        assert not item_mention(rng, 1, items).endswith(" hai")
        assert item_mention(rng, 2, items) != "nước"
    assert item_mention(rng, 0, items).startswith("bao tử")


def test_item_mention_without_safe_option_raises():
    rng = random.Random(0)
    with pytest.raises(SampleError):
        item_mention(rng, 0, ["COMBO 2", "COMBO 3"])  # only digit-bearing mentions are unique


def test_checker_uses_hash_rules_and_flags_forgotten_xn(tmp_path, capsys):
    from aitra.data.splits.labeled_tsv import check

    p = tmp_path / "t.tsv"
    p.write_text(
        "id\titems\tsentence\tlabel\n"
        "ok1\tBia Tiger x5 | Mực\tcâu một\t1=Phước:2; nguoi=Phước,Nam\n"
        "ok2\tLẩu | Bia\tcâu hai\t1=Phước:2,Nam:1; nguoi=Phước,Nam\n"
        "bad\tPhở bò | Trà đá\tcâu ba\t1=Phước:2; nguoi=Phước,Nam\n",
        encoding="utf-8",
    )
    assert check(p) == 1
    out = capsys.readouterr().out
    assert "row bad: item 1: one person counted 2" in out
    assert "row ok1" not in out and "row ok2" not in out
    assert "câu" not in out and "Phước" not in out  # ids and reasons only


def test_invariants_reject_new_number_or_money_token():
    # Amendment 2026-12-11: a paraphrase may not add an amount the computed split could contradict.
    patterns, joiners = parse_seeds("#joiners: +\nbao_nuoc\t{A} bao nước")
    ex = sample_example(random.Random(5), patterns, joiners, ["Phước"], ["Phở bò", "Trà đá"])
    assert check_invariants(ex.sentence + " nha", ex).ok
    for extra in (", mỗi người 50k", ", 20% tip", ", năm chục nghìn", ", 30 nghin"):
        inv = check_invariants(ex.sentence + extra, ex)
        assert not inv.ok and any("new number/money" in r for r in inv.reasons), extra
    assert check_invariants(ex.sentence + " cho đông vui", ex).ok  # "đông" is not "đồng"
