"""FT-3 (parser-ft-plan 14j): the "bao" rewrite keeps every amount, the audit's consequences, the closed rule."""

from __future__ import annotations

import pytest

from aitra.data.splits import ft3_data as fd
from aitra.parser import ft3_run as fr

REC = {"id": "t1-t", "template": "t1", "source": "template", "seed_ids": ["s09"], "families": ["con_lai"],
       "items": ["Udon", "Rau", "Cơm", "Trà"],
       "sentence": "An bao udon và Bình bao rau thì Chi & Dũng cùng nhau share cái còn lại",
       "truth": {"people": ["An", "Bình", "Chi", "Dũng"], "default_people": ["Chi", "Dũng"], "treats": [],
                 "assignments": [{"item": 0, "people": ["An"], "weights": None, "units": None},
                                 {"item": 1, "people": ["Bình"], "weights": None, "units": None}]}}


def test_bao_becomes_a_treat_with_the_same_amounts():
    new = fd.bao_to_treat(REC)
    assert new["truth"]["assignments"] == []
    assert new["truth"]["treats"] == [{"payer": "An", "covers": None, "items": [0]}, {"payer": "Bình", "covers": None, "items": [1]}]
    assert fd.amounts(new["truth"], 4) == fd.amounts(REC["truth"], 4)


def test_no_rewrite_when_an_amount_would_change_or_nobody_says_bao():
    whole = {**REC, "truth": {**REC["truth"], "treats": [{"payer": "An", "covers": None, "items": None}]}}
    assert fd.bao_to_treat(whole) is None or fd.amounts(fd.bao_to_treat(whole)["truth"], 4) == fd.amounts(whole["truth"], 4)
    assert fd.bao_to_treat({**REC, "sentence": "An có udon, Bình có rau, còn lại Chi & Dũng chia"}) is None


def test_only_templates_dropped_for_their_own_line_come_back():
    s38 = {**REC, "seed_ids": ["s38"]}
    assert fd.restorable(s38, [fd.BAD_PATTERNS["s38"]]) == "restored_khoi"
    assert fd.restorable(s38, [fd.BAD_PATTERNS["s38"], "a person in the answer shares nothing"]) is None
    assert fd.restorable({**s38, "source": "paraphrase"}, [fd.BAD_PATTERNS["s38"]]) is None
    assert fd.restorable({**REC, "seed_ids": ["s35"]}, [fd.BAD_PATTERNS["s35"]]) is None


def _audit(wrong: dict[str, int]) -> dict:
    marks, k = {}, 0
    for part, n in fd.AUDIT.items():
        for j in range(n):
            marks[f"t{k:05}-t"] = j >= wrong.get(part, 0)
            k += 1
    return {"n_sampled": 20, "n_marked": 20, "marks": marks,
            "right_by_source": {p: {"marked": n, "right": n - wrong.get(p, 0)} for p, n in fd.AUDIT.items()}}


def test_audit_one_wrong_drops_its_template_two_drop_the_part_and_ft3():
    assert fr.removals(_audit({})) == {"parts": [], "templates": [], "worth_running": True}
    one = fr.removals(_audit({"restored_khoi": 1}))
    assert one["parts"] == [] and one["templates"] == ["t00010"] and one["worth_running"]
    two = fr.removals(_audit({"restored_bao": 2}))
    assert two["parts"] == ["restored_bao"] and not two["worth_running"]
    with pytest.raises(SystemExit):
        fr.removals({**_audit({}), "n_marked": 19})


def _table(**d):
    names = ("cleaned_dev", "cleaned_dev_unseen", "original_dev", "original_dev_unseen", "target_all", "speaker",
             "shared_named_bare")
    return {g: {"ft3_minus_ft2": {"value": d.get(g, 0.0), "ci_low": d.get(f"{g}_low", d.get(g, 0.0) - 0.01)}} for g in names}


def test_rule_margins_from_14j():
    assert all(fr.conditions(_table(target_all=0.08, target_all_low=0.01, original_dev=-0.02, speaker=-0.03)).values())
    assert not fr.conditions(_table(target_all=0.079, target_all_low=0.01))["target"]
    assert not fr.conditions(_table(target_all=0.20, target_all_low=0.0))["target"]
    assert not fr.conditions(_table(target_all=0.20, original_dev_unseen=-0.021))["no_harm_original_dev_unseen"]
    assert not fr.conditions(_table(target_all=0.20, shared_named_bare=-0.031))["keep_shared_named_bare"]


def test_target_set_by_rule():
    rows = {"a": {**REC}, "b": {**REC, "seed_ids": ["s10"]}, "c": {**REC, "families": ["tru"], "seed_ids": ["s38"],
                                                                   "truth": {**REC["truth"], "default_people": None}},
            "d": {**REC, "families": ["deu"], "truth": {**REC["truth"], "default_people": None}}}
    why = {"a": [fr.BAD_PATTERNS["s09"]], "b": [fr.BAD_PATTERNS["s10"]], "c": [fr.BAD_PATTERNS["s38"]]}
    assert fr.target_ids(rows, why) == {"rest": ["a"], "exclusion": ["c"], "all": ["a", "c"]}
    assert fr.dev_ids(rows, why) == ["a", "c", "d"]
    assert fr.choose_epoch({"a": 1.0, "c": 0.0}, {"a": 0.0, "c": 1.0}, ["a", "c"]) == 2


def test_audit_summary_passes_only_if_each_part_does(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_split_pairs as audit

    pairs = tmp_path / "p.jsonl"
    pairs.write_text("{}\n", encoding="utf-8")
    sample = [{"id": f"t{k:05}-t", "source": "restored_bao" if k < 10 else "restored_khoi", "patterns": ["s09"]} for k in range(20)]
    drawn = {"audit": "FT-3 restored", "pass_min": 18, "pass_min_per_part": 9, "seed": 1, "sample": sample,
             "by_source": fd.AUDIT}
    marks = {s["id"]: {"ok": not (s["id"] in ("t00000-t", "t00001-t"))} for s in sample}
    out = audit.summarize([{"id": s["id"]} for s in sample], marks, pairs, 1, drawn, audit.CONVENTION_FT3)
    assert out["right"] == 18 and not out["passed"]  # 18 of 20, but one part has 2 wrong
    marks["t00001-t"] = {"ok": True}
    marks["t00015-t"] = {"ok": False}
    assert audit.summarize([{"id": s["id"]} for s in sample], marks, pairs, 1, drawn, audit.CONVENTION_FT3)["passed"]


def test_report_takes_s11_target_sentences_only(monkeypatch):
    rows = {"dev_unseen": {"a": {**REC, "seed_ids": ["s11"]}, "b": {**REC}, "c": {**REC, "seed_ids": ["s11"], "families": ["deu"],
                                                                                 "truth": {**REC["truth"], "default_people": None}}}}
    monkeypatch.setattr(fr, "_why", lambda: {})
    out = fr.report({"a": 1.0, "b": 1.0, "c": 1.0}, {"ft2": {"a": 0.0, "b": 1.0, "c": 0.0}}, rows)
    assert out["s11_target_all"]["ft3"]["n"] == 1 and out["s11_target_all"]["ft2"]["value"] == 0.0
    assert out["s11_target_all"]["ft3_minus_ft2"]["value"] == 1.0
