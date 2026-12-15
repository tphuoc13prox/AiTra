"""scripts/compare_review.py on fake labels in tmp folders (never the real set)."""

import json
import sys
from pathlib import Path

import pytest

from aitra.eval.labels import LabelRecord
from aitra.schema import Assignment, LineItem, Receipt, SplitInstruction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_review as cr  # noqa: E402

GROUPS = {"mismatch": ["m1", "m2"], "flagged": ["f1", "m2"], "sample": [f"s{i:02d}" for i in range(15)],
          "ai_checked": ["c1", "c2"]}


def _label(**kw) -> LabelRecord:
    r = Receipt(merchant="Quán Bí Mật", items=[LineItem(name="Lẩu bí mật", amount=300000),
                                               LineItem(name="Bia", quantity=3, unit_price=20000, amount=60000)],
                total=360000)
    s = SplitInstruction(people=["An", "Bình"], assignments=[Assignment(item=1, people=["An", "Bình"], units=[2, 1])])
    return LabelRecord(image="x.jpg", receipt=r, sentence="câu bí mật", split=s, source="web", **kw)


@pytest.fixture
def review(tmp_path):
    before, after = tmp_path / "before", tmp_path / "labels"
    before.mkdir(), after.mkdir()
    (tmp_path / "g.json").write_text(json.dumps(GROUPS), encoding="utf-8")

    def write(folder, stem, rec):
        (folder / f"{stem}.json").write_text(rec.model_dump_json(), encoding="utf-8")

    for g, stems in GROUPS.items():
        for s in stems:
            write(before, s, _label(labeler="ai-checked" if g == "ai_checked" else "ai-draft"))
            write(after, s, _label(labeler="ai-checked" if g == "ai_checked" else "Phuoc"))

    def change(stem, receipt=None, items=None, **kw):
        rec = _label(labeler="Phuoc").model_copy(update=kw)
        for k, v in (receipt or {}).items():
            setattr(rec.receipt, k, v)
        for i, upd in (items or {}).items():
            rec.receipt.items[i] = rec.receipt.items[i].model_copy(update=upd)
        write(after, stem, rec)

    def run(*extra):
        return cr.main(["--before", str(before), "--after", str(after), "--groups", str(tmp_path / "g.json"), *extra])

    return change, run, after


def test_nothing_corrected(review, capsys):
    _, run, _ = review
    assert run() == 0
    out = capsys.readouterr().out
    assert "sample: 0 of 15 bills corrected" in out and "0 of 15 sampled bills had an error (limit 2) -> NOT TRIGGERED" in out


def test_unscored_changes_are_not_errors(review, capsys):
    change, run, _ = review
    split = SplitInstruction(people=["Bình", "An"], assignments=[  # same split, written differently
        Assignment(item=0, people=["An", "Bình"]), Assignment(item=1, people=["An", "Bình"], weights=[2, 1])])
    change("s00", receipt={"merchant": None, "subtotal": 360000}, items={0: {"name": "LẨU  bí mật."}}, notes="x")
    change("s01", split=split)
    assert run() == 0 and "sample: 0 of 15" in capsys.readouterr().out


@pytest.mark.parametrize("field,kw", [
    ("item_name", {"items": {0: {"name": "Lẩu bi mật"}}}),  # a missing diacritic is an error (strict key)
    ("quantity", {"items": {1: {"quantity": 4}}}),
    ("amount", {"items": {0: {"amount": 310000}}}),
    ("discount", {"receipt": {"discount": 10000}}),
    ("service_fee", {"receipt": {"service_fee": 5000}}),
    ("vat", {"receipt": {"vat": 8000}}),
    ("vat", {"receipt": {"vat_included": True}}),
    ("total", {"receipt": {"total": 350000}}),
    ("item_lines", {"receipt": {"items": [LineItem(name="Lẩu bí mật", amount=300000)]}, "split": None}),
    ("split", {"split": SplitInstruction(people=["An", "Bình"])}),
    ("split", {"split": None}),
])
def test_every_scored_field_is_detected(review, tmp_path, field, kw):
    change, run, _ = review
    change("s03", **kw)
    assert run("--out", str(tmp_path / "r.json")) == 0  # one error: reported, rule not triggered
    r = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert field in r["groups"]["sample"]["corrected_stems"]["s03"] and r["sample_errors"] == 1


def test_two_errors_in_the_sample_trigger_the_rule_and_nothing_leaks(review, tmp_path, capsys):
    change, run, _ = review
    change("s03", receipt={"total": 350000, "discount": 10000})
    assert run() == 0
    change("m2", receipt={"total": 1})  # in two groups, counted once in the total; never in the sample
    change("f1", sentence="câu khác", split=SplitInstruction(people=["An"]))
    assert run() == 0
    change("s07", items={1: {"amount": 61000}})
    capsys.readouterr()
    assert run("--out", str(tmp_path / "r.json")) == 3
    out = capsys.readouterr().out
    assert "mismatch: 1 of 2" in out and "flagged: 2 of 2" in out and "sample: 2 of 15" in out
    assert "bills per field: amount 1, discount 1, total 1" in out and "review list: 4 of 18 bills corrected" in out
    assert "both changed" in out and "2 of 15 sampled bills had an error (limit 2) -> TRIGGERED" in out
    for text in (out, (tmp_path / "r.json").read_text(encoding="utf-8")):
        assert not any(w in text for w in ("bí mật", "Bí Mật", "Bia", "Bình", "350", "61000", "câu"))


def test_unfinished_review_is_not_final(review, capsys):
    change, run, after = review
    change("s01", labeler="ai-draft")
    (after / "s02.json").write_text('{"image": "bí mật"', encoding="utf-8")
    change("c1", labeler="ai-checked", receipt={"total": 1})  # an unreviewed bill must not change
    change("s04", exclude=True, exclude_reason="mờ")
    assert run() == 2
    out = capsys.readouterr().out
    assert "not saved by Phuoc yet: s01" in out and "missing or unreadable: s02" in out and "bí mật" not in out
    assert "excluded in the review, not compared: s04" in out and "NOT FINAL" in out and "2 bills are still open" in out
    assert "ai_checked (not on the review list): 1 of 2 bills corrected" in out
    change("s05", receipt={"total": 1})
    change("s06", receipt={"total": 1})
    assert run() == 3  # two errors trigger the rule even before the review is finished


def test_record_is_checked_and_real_look_is_logged(review, tmp_path, monkeypatch):
    _, run, after = review
    bad = tmp_path / "bad.json"
    for change, msg in (({"sample": ["s00"]}, "must hold 15"), ({"ai_checked": ["s00"]}, "both reviewed and ai_checked")):
        bad.write_text(json.dumps({**GROUPS, **change}), encoding="utf-8")
        with pytest.raises(SystemExit, match=msg):
            cr.load_groups(bad)
    monkeypatch.setattr(cr, "is_real_path", lambda p: True)
    args = ["--before", str(tmp_path / "before"), "--after", str(after), "--groups", str(tmp_path / "g.json")]
    log = tmp_path / "looks.csv"
    with pytest.raises(SystemExit, match="--who"):
        cr.main(args, look_log=log)
    assert cr.main(args + ["--who", "S5"], look_log=log) == 0
    assert "compare:review" in log.read_text(encoding="utf-8")
