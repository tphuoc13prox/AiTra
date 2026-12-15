"""FT-2 data removals, epoch choice and decision rule (made-up numbers; no model)."""

from __future__ import annotations

import json

import pytest

from aitra.parser import ft2_run as f


def _audits(wrong_second=(), wrong_extra=None, n_extra=20):
    sample = [{"id": f"t{k:05d}-t", "source": "template", "patterns": [f"s{k // 2 + 1:02d}"]} for k in range(38)]
    sample += [{"id": f"t{k:05d}-p0", "source": "paraphrase", "patterns": ["s01"]} for k in range(38, 50)]
    marks = {s["id"]: s["id"] not in wrong_second for s in sample}
    second = {"n_sampled": 50, "n_marked": 50, "right": sum(marks.values()), "passed": sum(marks.values()) >= 45, "marks": marks}
    wrong, sizes = {"speaker": 0, "shared": 0, "repaired": 0} | (wrong_extra or {}), {"speaker": 8, "shared": 8, "repaired": 4}
    em = {f"t9{p}{k}-t#{p}": k >= wrong[p] for p, n in sizes.items() for k in range(n)}
    extra = {"n_sampled": 20, "n_marked": n_extra, "right": sum(em.values()), "passed": sum(em.values()) >= 18, "marks": em,
             "right_by_source": {p: {"right": n - wrong[p], "marked": n} for p, n in sizes.items()}}
    return second, {"sample": sample}, extra


def test_clean_audits_remove_nothing():
    assert f.removals(*_audits()) == {"seed_lines": [], "parts": [], "templates": [], "worth_running": True}


def test_unfinished_or_failed_audits_stop():
    with pytest.raises(SystemExit, match="not finished"):
        f.removals(*_audits(n_extra=19))
    with pytest.raises(SystemExit, match="no FT-2"):
        f.removals(*_audits([f"t{k:05d}-t" for k in range(0, 12, 2)]))


def test_a_seed_line_goes_only_when_both_its_templates_are_wrong():
    out = f.removals(*_audits(["t00000-t", "t00001-t", "t00004-t", "t00040-p0"]))
    assert out["seed_lines"] == ["s01"] and out["templates"] == ["t00000", "t00001", "t00004", "t00040"]


@pytest.mark.parametrize("wrong, parts, run", [
    ({"repaired": 2}, ["repaired"], True), ({"shared": 2}, ["shared"], False), ({"speaker": 1, "shared": 1}, [], True),
    ({"speaker": 1, "shared": 1, "repaired": 1}, ["repaired"], True), ({"speaker": 3}, ["speaker"], False)])
def test_parts_removed_by_the_extra_audit(wrong, parts, run):
    out = f.removals(*_audits(wrong_extra=wrong))
    assert (out["parts"], out["worth_running"]) == (parts, run)


def test_everything_made_from_a_removed_pair_goes_too():
    rec = lambda i, part, seed="s05": {"id": i, "part": part, "template": i.split("-")[0], "seed_ids": [seed, "s23"]}  # noqa: E731
    out = {"parts": ["repaired"], "seed_lines": ["s08"], "templates": ["t00007"]}
    assert f.keep(rec("t1-t", "cleaned"), out) and f.keep(rec("t1-t#named#tui", "speaker"), out)
    assert not f.keep(rec("t1-t#fixed", "repaired"), out)
    assert not f.keep(rec("t1-t#fixed#tui", "speaker"), out)  # a speaker version of a repaired pair
    assert not f.keep(rec("t1-t#bare", "shared", "s08"), out)
    assert not f.keep(rec("t00007-t#mình", "speaker"), out)


def test_epoch_choice_and_its_tie():
    ids = ["a", "b"]
    assert f.choose_epoch({"a": 1, "b": 1, "x": 0}, {"a": 1, "b": 0, "x": 1}, ids) == 1  # x is not in the cleaned set
    assert f.choose_epoch({"a": 1, "b": 0}, {"a": 0, "b": 1}, ids) == 2


def _g(**kw):
    base = {"cleaned_dev": (-0.02, -0.04), "cleaned_dev_unseen": (0.0, -0.01), "shared_named_bare": (0.30, 0.2), "speaker": (0.10, 0.05)}
    return {k: dict(zip(("value", "ci_low"), v)) for k, v in (base | kw).items()}


def test_the_rule_at_its_limits():
    assert all(f.conditions(_g()).values())
    assert not f.conditions(_g(cleaned_dev=(-0.021, -0.04)))["no_harm_dev"]
    assert not f.conditions(_g(cleaned_dev_unseen=(-0.03, -0.04)))["no_harm_dev_unseen"]
    assert not f.conditions(_g(shared_named_bare=(0.29, 0.2)))["shared"]
    assert not f.conditions(_g(speaker=(0.2, 0.0)))["speaker"]


def test_gain_counts_sentences_and_resamples_receipts():
    new = {f"r{k}#{v}": 1.0 for k in range(10) for v in ("named", "bare")}
    old = {i: float(i.startswith("r1#")) for i in new}
    g = f.gain(new, old, list(new), lambda i: i.split("#")[0])
    assert g["n"] == 20 and g["value"] == pytest.approx(0.9)


def test_status_codes(tmp_path):
    out = tmp_path / "p.jsonl"
    run = lambda a="D:/a": f.main(["status", "--out", str(out), "--adapter", a])  # noqa: E731
    with pytest.raises(SystemExit) as e:
        run()
    assert e.value.code == 1
    meta = {"adapter": "D:\\a", "n": 4, "done": 4}
    out.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    run()
    with pytest.raises(SystemExit) as e:
        run("D:/b")
    assert e.value.code == 3
