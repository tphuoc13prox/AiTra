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
    assert len(patterns) == 10 and joiners == ["+", "với"]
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
        "t1\tPhở bò | Trà đá\tPhước phở bò, Khôi trà đá\t1=Phước; 2=Khôi\n",
        encoding="utf-8",
    )
    (row,) = load_labeled_tsv(p)
    assert row.items == ["Phở bò", "Trà đá"] and row.label.assignments[1].people == ["Khôi"]
    assert check(p) == 0
    p.write_text("id\titems\tsentence\tlabel\nt1\tPhở bò\tx\t3=Phước\n", encoding="utf-8")
    assert check(p) == 1
