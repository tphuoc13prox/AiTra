"""The filter after the failed D2 audit and the second audit (made-up sentences only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_split_pairs as audit  # noqa: E402
from aitra.data.splits import audit_sample, clean, ft2_data, verify  # noqa: E402
from aitra.schema import Assignment, SplitInstruction, Treat  # noqa: E402


def _rec(sentence: str, people: list[str], owns=(), *, items=("Lẩu thái", "Mực nướng", "Bia Tiger"), seed="s05",
         source="template", treats=(), default=None, families=("rieng",), n=0) -> dict:
    truth = SplitInstruction(people=people, default_people=default, treats=list(treats),
                             assignments=[Assignment(item=i, people=list(p)) for i, p in owns])
    return {"id": f"t{n:05d}-{'t' if source == 'template' else 'p0'}", "template": f"t{n:05d}", "source": source,
            "seed_ids": [seed] if isinstance(seed, str) else list(seed), "families": list(families), "items": list(items),
            "quantities": [1.0] * len(items), "sentence": sentence, "truth": truth.model_dump()}


GOOD = _rec("An ăn lẩu thái, Bình ăn mực nướng, còn lại chia đều", ["An", "Bình"], [(0, ["An"]), (1, ["Bình"])])


def test_a_clear_pair_stays_and_the_convention_is_no_reason_to_drop():
    assert clean.reasons(GOOD, GOOD["sentence"]) == []
    one_dish = _rec("3 người chia đều lẩu thái", ["Người 1", "Người 2", "Người 3"], seed="s01", families=("deu",))
    assert clean.reasons(one_dish, one_dish["sentence"]) == []


@pytest.mark.parametrize("rec, why", [
    (_rec("An có 1 phần lẩu thái", ["An"], [(0, ["An"])]), "one person"),
    (GOOD | {"seed_ids": ["s35"]}, "contradiction"),
    (_rec("món lẩu chia giữa An, Bình, Chi", ["An", "Bình", "Chi", "Dũng", "Người 5"], seed="s36"), "does not list"),
    (_rec("An ăn lẩu, còn lại Bình và Chi chia", ["An", "Bình", "Chi"], [(0, ["An"])], items=["Lẩu thái"]), "shares nothing"),
    (_rec("An bao nước", ["An", "Bình"], items=("Lẩu thái", "Sake maki"), families=("deu", "bao_nuoc"),
          treats=[Treat(payer="An", items=[1])]), "drinks"),
    (_rec("An bao nước", ["An", "Bình"], items=("Co ca", "Bia Tiger"), families=("deu", "bao_nuoc"),
          treats=[Treat(payer="An", items=[1])]), "drinks"),
])
def test_unclear_pairs_go(rec, why):
    assert any(why in x for x in clean.reasons(rec, rec["sentence"]))


def test_clear_drinks_stay():
    rec = _rec("An bao nước", ["An", "Bình"], families=("deu", "bao_nuoc"), treats=[Treat(payer="An", items=[2])])
    assert clean.reasons(rec, rec["sentence"]) == []


@pytest.mark.parametrize("sentence, why", [
    ("An ăn lẩu thái, Bình ăn mực nướng, còn lại các bạn chia đều", "adds people"),
    ("An an lau thai, Binh an muc nuong, con lai cac ban chia deu", "adds people"),
    ("An ăn lẩu thái, Bình ăn mực nướng, còn lại chia đều, không ai trả gì", "nobody pays"),
    ("An ăn lẩu thái, Bình ăn mực nướng, An bao còn lại chia đều", "adds a treat"),
    ("An ăn lẩu thái, Bình ăn mực nướng, còn lại cùng ăn", "lost the word"),
    ("An ăn lẩu thái, mực nướng Bình ăn, còn lại chia đều", "whose dish"),
])
def test_paraphrases_that_change_the_meaning_go(sentence, why):
    rec = GOOD | {"source": "paraphrase", "sentence": sentence}
    assert any(why in x for x in clean.reasons(rec, GOOD["sentence"]))
    # the same words in the template are the template's own meaning
    assert not any(why in x for x in clean.reasons(rec, sentence)) or why == "whose dish"


def _many() -> list[dict]:
    recs = []
    for n in range(400):
        seed = [f"s{n % 19 + 1:02d}"] + ([f"s{23 + n % 7}"] if n % 3 == 0 else [])
        recs.append(_rec(f"câu bí mật {n}", ["An", "Bình"], seed=seed, n=n))
        if n % 4 == 0:
            recs.append(recs[-1] | {"id": f"t{n:05d}-p0", "source": "paraphrase"})
    return recs


def test_sample_is_fixed_covers_the_patterns_and_skips_templates_already_read():
    recs, seen = _many(), {f"t{n:05d}" for n in range(40)}
    a, b = audit_sample.draw(recs, seen), audit_sample.draw(list(reversed(recs)), seen)
    assert [r["id"] for r in a] == [r["id"] for r in b] and len({r["id"] for r in a}) == 50
    assert not {r["template"] for r in a} & seen
    fills = [r["seed_ids"][0] for r in a if r["source"] == "template"]
    assert len(fills) == 38 and all(fills.count(p) == 2 for p in set(fills))


def test_second_audit_shows_the_convention_and_keeps_the_first_audit_files(tmp_path, monkeypatch, capsys):
    pairs, first = tmp_path / "pairs_train.jsonl", tmp_path / "d2-audit.json"
    pairs.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in _many()), encoding="utf-8")
    first.write_text(json.dumps({"marks": {"t00000-p0": True}}), encoding="utf-8")
    sample = tmp_path / "sample.json"
    audit_sample.main(["--pairs", str(pairs), "--seen", str(first), "--out", str(sample)])
    manifest = tmp_path / "manifest-S.json"
    manifest.write_text(json.dumps({"manifest_format": "aitra-test-manifest/1", "batch": "S",
                                    "counts": {"sentence_rows": 120}}), encoding="utf-8")
    answers = iter(["s", "ghi chú riêng"] + ["d"] * 49)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    args = ["--second", "--pairs", str(pairs), "--sample", str(sample), "--marks", str(tmp_path / "m.jsonl"),
            "--summary", str(tmp_path / "s.json"), "--manifest-s", str(manifest)]
    audit.main(args)
    shown = capsys.readouterr().out
    assert shown.count("câu không nhắc tới: chia đều cho tất cả") == 50 and "D2b ĐẠT" in shown
    text = (tmp_path / "s.json").read_text(encoding="utf-8")
    s = json.loads(text)
    assert (s["audit"], s["right"], s["wrong"], s["passed"]) == ("D2b", 49, 1, True)
    assert sum(v["marked"] for v in s["right_by_source"].values()) == 50 and len(s["wrong_by_pattern"]) == 1
    assert "câu bí mật" not in text and "ghi chú riêng" not in text
    assert audit.SECOND["marks"] != audit.MARKS and audit.SECOND["summary"] != audit.SUMMARY
    pairs.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        audit.main(args)


@pytest.mark.parametrize("listed, left", [("An & Bình & Chi", "Bình & Chi"), ("Bình và An và Chi", "Bình và Chi"),
                                          ("Bình, Chi, An", "Bình, Chi")])
def test_repair_removes_the_excluded_person_from_the_sharers(listed, left):
    rec = _rec(f"An không ăn lẩu thái, còn lại {listed} đều share lẩu thái nha!, An trả Bình", ["An", "Bình", "Chi"],
               [(0, ["Bình", "Chi"])], seed="s35", families=("tru",))
    got = ft2_data.repair_s35(rec)
    assert got["sentence"] == f"An không ăn lẩu thái, còn lại {left} đều share lẩu thái nha!, An trả Bình"
    assert got["truth"] == rec["truth"] and got["base_id"] == rec["id"]


def test_repair_gives_up_when_one_sharer_is_left_or_names_overlap():
    one = _rec("An không ăn lẩu thái, còn lại An & Bình đều share lẩu thái", ["An", "Bình"], [(0, ["Bình"])], seed="s35")
    assert ft2_data.repair_s35(one) is None
    part = _rec("Tí không ăn lẩu thái, còn lại Tí Tí & Tí & Bình đều share lẩu thái", ["Tí", "Tí Tí", "Bình"],
                [(0, ["Tí Tí", "Bình"])], seed="s35")
    got = ft2_data.repair_s35(part)
    assert got is None or "còn lại Tí Tí & Bình đều" in got["sentence"]


def test_screen_lists_the_dishes_the_sentence_does_not_mention_separately():
    rec = _rec("2 người chia đều lẩu thái", ["Người 1", "Người 2"], seed="s01", families=("deu",))
    assert verify.unmentioned_items(rec) == [1, 2]
    text = audit.describe(rec, [1, 2])
    assert any("Món 1 (Lẩu thái): chia đều cho Người 1, Người 2" in x for x in text)
    assert "  Không nhắc tới, chia đều cho cả nhóm: món 2 (Mực nướng); món 3 (Bia Tiger)" in text
    rest = _rec("An ăn lẩu, còn lại Bình và Chi chia", ["An", "Bình", "Chi"], [(0, ["An"])], default=["Bình", "Chi"])
    assert "  Không nhắc tới, chia đều cho Bình, Chi: món 2 (Mực nướng); món 3 (Bia Tiger)" in audit.describe(rest, [1, 2])


def test_a_short_dish_name_means_the_line_that_has_an_owner():
    rec = _rec("An uống trà, còn lại chia đều", ["An", "Bình"], [(0, ["An"])], items=("Trà đào", "Trà vải", "Mực nướng"))
    assert verify.unmentioned_items(rec) == [1, 2]
