"""Day-of tools on synthetic data in tmp folders: hash --check, seen-in-development list, label checks,
--write-ids, the look-log CLI, the runner's --look-log, and the D2 audit helper (never the real set)."""

import json
import sys
from pathlib import Path

import pytest

from aitra.eval.labels import LabelRecord
from aitra.eval.looklog import main as looklog_main
from aitra.eval.looklog import read_looks
from aitra.schema import Assignment, LineItem, Receipt, SplitInstruction, Treat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_split_pairs as audit  # noqa: E402
import hash_test_set  # noqa: E402


def _real(root: Path, n=4):
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for i in range(n):
        stem = f"r{i}"
        (root / "images" / f"{stem}.jpg").write_bytes(b"img %d" % i)
        r = Receipt(items=[LineItem(name="Lẩu", amount=100000)], total=100000)
        s = SplitInstruction(people=["Tôi", "An"])
        rec = LabelRecord(image=f"{stem}.jpg", receipt=r, sentence="câu", split=s, source="own",
                          sentence_by="author", labeler="Phuoc")
        (root / "labels" / f"{stem}.json").write_text(rec.model_dump_json(), encoding="utf-8")


@pytest.mark.parametrize("seen_list", ["seen_in_development.txt", "seen_by_claude.txt"])  # new and earlier name
def test_check_writes_nothing_and_reports_stems(tmp_path, capsys, seen_list):
    real, out = tmp_path / "real", tmp_path / "m.json"
    _real(real)
    args = ["--root", str(real), "--batch", "A", "--out", str(out)]
    assert hash_test_set.main(args + ["--check"]) == 0 and not out.exists()
    assert "check OK, nothing written" in capsys.readouterr().out

    (real / seen_list).write_text("# pins seen on 8 Dec\nr1.jpg   # by the coordinator\n", encoding="utf-8")
    (real / "labels" / "r2.json").write_text(json.dumps({"label_format": "aitra-label/1"}), encoding="utf-8")
    lab = LabelRecord(image="r3.jpg", sentence="câu", source="web")  # scored, no receipt
    (real / "labels" / "r3.json").write_text(lab.model_dump_json(), encoding="utf-8")
    assert hash_test_set.main(args + ["--check"]) == 2 and not out.exists()
    shown = capsys.readouterr().out
    assert "seen_in_development.txt are still scored" in shown and ": r1" in shown
    assert "do not match the label format" in shown and "r2" in shown
    assert "have no receipt" in shown and "r3" in shown

    rec = LabelRecord.model_validate_json((real / "labels" / "r0.json").read_text(encoding="utf-8"))
    for stem in ("r1", "r2", "r3"):  # Phuoc's fixes: exclude the seen photo, re-save, finish
        fixed = rec.model_copy(update={"image": f"{stem}.jpg", "exclude": stem == "r1",
                                       "exclude_reason": "seen-in-development" if stem == "r1" else None})
        (real / "labels" / f"{stem}.json").write_text(fixed.model_dump_json(), encoding="utf-8")
    assert hash_test_set.main(args) == 0 and out.exists()
    m = json.loads(out.read_text(encoding="utf-8"))
    assert m["ids"] == ["r0", "r2", "r3"] and m["excluded"] == ["r1"]


def test_duplicate_names_both_files(tmp_path, capsys):
    real = tmp_path / "real"
    _real(real, n=2)
    (real / "images" / "r9.jpg").write_bytes(b"img 0")
    (real / "labels" / "r9.json").write_text(
        (real / "labels" / "r0.json").read_text(encoding="utf-8").replace("r0.jpg", "r9.jpg"), encoding="utf-8")
    assert hash_test_set.main(["--root", str(real), "--batch", "A", "--check"]) == 2
    assert "r9 (same as r0)" in capsys.readouterr().out


def test_verify_writes_ids(tmp_path, capsys):
    real, out, ids = tmp_path / "real", tmp_path / "m.json", tmp_path / "g2" / "ids.txt"
    _real(real, n=3)
    assert hash_test_set.main(["--root", str(real), "--batch", "A", "--out", str(out)]) == 0
    assert hash_test_set.main(["--verify", str(out), "--write-ids", str(ids)]) == 0
    assert ids.read_text(encoding="utf-8").split() == ["r0", "r1", "r2"]


def test_looklog_cli(tmp_path):
    log = tmp_path / "looks.csv"
    assert looklog_main(["--who", "S1", "--gate", "gate2", "--what", "predict:reader finetuned",
                         "--manifest", "results/test-set/manifest-A.json", "--look-log", str(log)]) == 0
    row = read_looks(log)[0]
    assert row["who"] == "S1" and row["gate"] == "gate2" and row["what"] == "predict:reader finetuned"


def test_runner_look_log_option(tmp_path):
    from aitra.eval.manifest import build_manifest
    from aitra.eval.run import main

    real = tmp_path / "real"
    _real(real, n=3)
    man = tmp_path / "m.json"
    man.write_text(json.dumps(build_manifest(real, "A")), encoding="utf-8")
    pred = real / "predictions" / "gate2" / "ft"
    pred.mkdir(parents=True)
    log = tmp_path / "dry-looks.csv"
    main(["reader", "--name", "g2", "--gold", str(real / "labels"), "--system", f"finetuned={pred}", "--gate", "gate2",
          "--who", "S1+S5", "--manifest", str(man), "--out", str(tmp_path / "r.json"), "--B", "50",
          "--look-log", str(log)], real_dir=real)
    assert read_looks(log)[0]["what"].startswith("eval:reader system=finetuned")


# ---- D2 audit ------------------------------------------------------------------------------


def _pairs(path: Path, n=60):
    t = SplitInstruction(people=["Tôi", "An", "Bình"], default_people=["An", "Bình"],
                         assignments=[Assignment(item=0, people=["Tôi"]),
                                      Assignment(item=1, people=["An", "Bình"], units=[2, 1]),
                                      Assignment(item=2, people=["An", "Bình"], weights=[2, 1])],
                         treats=[Treat(payer="Bình", covers=["Tôi"], items=[0])])
    rows = [{"id": f"p{k:03d}", "source": "paraphrase" if k % 4 else "template",
             "items": ["Lẩu thái", "Bia Tiger", "Mực nướng"], "quantities": [1, 5, 1],
             "sentence": f"câu bí mật {k}", "truth": t.model_dump()} for k in range(n)]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _manifest_s(tmp_path: Path, batch="S", rows=120) -> Path:
    p = tmp_path / "manifest-S.json"
    p.write_text(json.dumps({"manifest_format": "aitra-test-manifest/1", "batch": batch,
                             "counts": {"sentence_rows": rows}}), encoding="utf-8")
    return p


def test_audit_refuses_without_batch_s_manifest(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    _pairs(pairs)
    base = ["--pairs", str(pairs), "--marks", str(tmp_path / "marks.jsonl"), "--summary", str(tmp_path / "s.json")]
    with pytest.raises(SystemExit, match="does not exist yet"):
        audit.main(base + ["--manifest-s", str(tmp_path / "none.json")])
    with pytest.raises(SystemExit, match="not a batch-S manifest"):
        audit.main(base + ["--manifest-s", str(_manifest_s(tmp_path, batch="A"))])
    with pytest.raises(SystemExit, match="not a batch-S manifest"):
        audit.main(base + ["--manifest-s", str(_manifest_s(tmp_path, rows=0))])


def test_audit_sample_is_fixed_and_paraphrase_only(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    _pairs(pairs, n=100)
    loaded = audit.load_pairs(pairs, "paraphrase")
    a = [r["id"] for r in audit.sample_pairs(loaded)]
    b = [r["id"] for r in audit.sample_pairs(list(reversed(loaded)))]
    assert a == b and len(a) == 50 and len(set(a)) == 50
    assert all(int(i[1:]) % 4 for i in a)  # no template pairs


def test_audit_describe_is_readable_vietnamese(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    _pairs(pairs, n=2)
    text = "\n".join(audit.describe(audit.load_pairs(pairs, None)[0]))
    assert "2. Bia Tiger x5" in text and "Món 1 (Lẩu thái): của Tôi" in text
    assert "An 2, Bình 1 (trên 5); còn 2 chia đều cho An, Bình" in text
    assert "theo tỉ lệ An 2 phần, Bình 1 phần" in text
    assert "Bao: Bình trả phần của Tôi (món 1)" in text


def test_audit_resumes_and_summary_has_no_sentences(tmp_path, capsys):
    pairs, marks, summary = tmp_path / "pairs.jsonl", tmp_path / "marks.jsonl", tmp_path / "s.json"
    _pairs(pairs, n=80)
    sample = audit.sample_pairs(audit.load_pairs(pairs, "paraphrase"))
    answers = iter(["d", "s", "món 2 sai", "x", "b", "q"])
    got = audit.audit(sample, marks, ask=lambda _: next(answers), show=lambda _: None)
    assert [m["ok"] for m in got.values()] == [True, False]
    answers = iter(["d"] * 100)
    got = audit.audit(sample, marks, ask=lambda _: next(answers), show=lambda _: None)
    assert len(got) == 50 and sum(not m["ok"] for m in got.values()) == 1
    s = audit.summarize(sample, got, pairs, audit.SEED)
    assert (s["right"], s["wrong"], s["passed"]) == (49, 1, True)
    text = json.dumps(s, ensure_ascii=False)
    assert "câu bí mật" not in text and "món 2 sai" not in text


def test_runner_requires_predict_looks(tmp_path):
    from aitra.eval.manifest import build_manifest
    from aitra.eval.run import main

    real = tmp_path / "real"
    _real(real, n=3)
    man = tmp_path / "m.json"
    man.write_text(json.dumps(build_manifest(real, "A")), encoding="utf-8")
    g2 = real / "predictions" / "gate2"
    for d in ("ft", "zs"):
        (g2 / d).mkdir(parents=True)
    log = tmp_path / "looks.csv"
    args = ["reader", "--name", "g2", "--gold", str(real / "labels"), "--system", f"finetuned={g2 / 'ft'}",
            "--baseline", f"zeroshot={g2 / 'zs'}", "--gate", "gate2", "--who", "S1+S5", "--manifest", str(man),
            "--out", str(tmp_path / "r.json"), "--B", "50", "--look-log", str(log), "--require-predict-looks"]
    looklog_main(["--who", "S1", "--gate", "gate2", "--what", "predict:reader finetuned", "--look-log", str(log)])
    looklog_main(["--who", "S1", "--gate", "gate1", "--what", "predict:reader zeroshot", "--look-log", str(log)])
    looklog_main(["--who", "S1", "--gate", "gate2", "--what", "predict:reader zeroshot2", "--look-log", str(log)])
    with pytest.raises(SystemExit, match="for: zeroshot"):
        main(args, real_dir=real)
    assert not (tmp_path / "r.json").exists() and len(read_looks(log)) == 3  # nothing scored, nothing logged
    looklog_main(["--who", "S1", "--gate", "gate2", "--what", "predict:reader zeroshot", "--look-log", str(log)])
    main(args, real_dir=real)
    assert read_looks(log)[-1]["what"].startswith("eval:reader")


def test_check_prints_bills_with_sentences(tmp_path, capsys):
    real = tmp_path / "real"
    _real(real, n=3)
    rec = LabelRecord.model_validate_json((real / "labels" / "r2.json").read_text(encoding="utf-8"))
    (real / "labels" / "r2.json").write_text(rec.model_copy(update={"split": None, "sentence": ""}).model_dump_json(),
                                             encoding="utf-8")
    assert hash_test_set.main(["--root", str(real), "--batch", "A", "--check"]) == 0
    shown = capsys.readouterr().out
    assert "E2E: 2 of 3 scored bills have a sentence and split" in shown
    assert "only 2 bills with a sentence (< 20)" in shown and "r2" in shown


def test_e2e_uses_only_bills_with_a_sentence(tmp_path):
    from aitra.eval.run import load_gold

    real = tmp_path / "real"
    _real(real, n=3)
    rec = LabelRecord.model_validate_json((real / "labels" / "r1.json").read_text(encoding="utf-8"))
    (real / "labels" / "r1.json").write_text(rec.model_copy(update={"split": None, "sentence": ""}).model_dump_json(),
                                             encoding="utf-8")
    meta, sources = {}, {}
    gold = load_gold("e2e", real / "labels", ["r0", "r1", "r2"], sources, meta)
    assert sorted(gold) == ["r0", "r2"] and sorted(sources) == ["r0", "r2"]
    assert meta["e2e_left_out_no_sentence"] == ["r1"]


def test_friend_source_is_counted_and_reported_like_the_others(tmp_path, capsys):
    from aitra.eval.run import main

    real, out = tmp_path / "real", tmp_path / "m.json"
    _real(real, n=4)
    for stem, src in (("r1", "friend"), ("r2", "friend"), ("r3", "web")):
        p = real / "labels" / f"{stem}.json"
        rec = LabelRecord.model_validate_json(p.read_text(encoding="utf-8"))
        p.write_text(rec.model_copy(update={"source": src}).model_dump_json(), encoding="utf-8")
    assert hash_test_set.main(["--root", str(real), "--batch", "A", "--out", str(out)]) == 0
    assert "only 2 scored 'friend' receipts" in capsys.readouterr().out
    m = json.loads(out.read_text(encoding="utf-8"))
    assert [m["counts"][f"scored_{s}"] for s in ("own", "friend", "web")] == [1, 2, 1]
    assert m["sources"]["r1"] == "friend" and m["counts"]["scored_source_missing"] == 0

    pred = real / "predictions" / "gate2" / "ft"
    pred.mkdir(parents=True)
    res = main(["reader", "--name", "g2", "--gold", str(real / "labels"), "--system", f"finetuned={pred}",
                "--gate", "gate2", "--who", "S1+S5", "--manifest", str(out), "--out", str(tmp_path / "r.json"),
                "--B", "50", "--look-log", str(tmp_path / "looks.csv")], real_dir=real)
    assert {k: v["n_units"] for k, v in res["by_source"].items()} == {"own": 1, "friend": 2, "web": 1}


def test_hash_refuses_unreviewed_ai_drafts(tmp_path, capsys):
    real, out = tmp_path / "real", tmp_path / "m.json"
    _real(real, n=30)
    args = ["--root", str(real), "--batch", "A", "--out", str(out)]

    def mark(stem, labeler, **kw):
        p = real / "labels" / f"{stem}.json"
        rec = LabelRecord.model_validate_json(p.read_text(encoding="utf-8"))
        p.write_text(rec.model_copy(update={"labeler": labeler, "sentence": "câu bí mật", **kw}).model_dump_json(),
                     encoding="utf-8")

    for i in range(30):
        mark(f"r{i}", "ai-draft")
    for extra in (["--check"], []):  # the check and the real hash both refuse
        assert hash_test_set.main(args + extra) == 2 and not out.exists()
        line = next(x for x in capsys.readouterr().out.splitlines() if "AI drafts not reviewed" in x)
        assert line.startswith("  30 ") and all(f"r{i}" in line.split(": ")[-1].split(", ") for i in range(30))
        assert "bí mật" not in line
    for i in range(29):
        mark(f"r{i}", "Phuoc")
    assert hash_test_set.main(args + ["--check"]) == 2
    assert capsys.readouterr().out.count(": r29\n") == 1
    mark("r29", "ai-draft", exclude=True, exclude_reason="mờ")  # excluded: not scored, does not block
    assert hash_test_set.main(args) == 0 and out.exists()


def test_sentence_origin_is_counted_hashed_and_reported(tmp_path, capsys, monkeypatch):
    from aitra.calc import split as calc_split
    from aitra.eval.run import main

    real, out = tmp_path / "real", tmp_path / "m.json"
    _real(real, n=5)
    mdir = tmp_path / "test-set"
    mdir.mkdir()
    monkeypatch.setattr(hash_test_set, "MANIFEST_DIR", mdir)

    def edit(stem, **kw):
        p = real / "labels" / f"{stem}.json"
        rec = LabelRecord.model_validate_json(p.read_text(encoding="utf-8"))
        p.write_text(rec.model_copy(update=kw).model_dump_json(), encoding="utf-8")

    for stem in ("r0", "r1", "r2"):  # saved before the field existed
        edit(stem, sentence_by=None)
    edit("r4", sentence=None, split=None, sentence_by=None)
    args = ["--root", str(real), "--batch", "A", "--out", str(out)]
    assert hash_test_set.main(args) == 2 and not out.exists()
    assert "do not say who wrote the sentence" in (shown := capsys.readouterr().out) and "save: r0, r1, r2\n" in shown

    (mdir / "e2e-draw.json").write_text(json.dumps({"drawn": [{"stem": "r0"}, {"stem": "r1"}, {"stem": "r3"}],
                                                    "already_had_a_sentence": ["r2"]}), encoding="utf-8")
    assert hash_test_set.main(args) == 0  # r3 was drawn, then rewritten by the author: its own field wins
    assert "E2E sentences: 2 written by the author, 2 drafted by an AI model" in capsys.readouterr().out
    m = json.loads(out.read_text(encoding="utf-8"))
    assert m["sentence_by"] == {"r0": "ai", "r1": "ai", "r2": "author", "r3": "author"}

    pred = real / "predictions" / "e2e" / "app"
    pred.mkdir(parents=True)
    lab = LabelRecord.model_validate_json((real / "labels" / "r0.json").read_text(encoding="utf-8"))
    for i in range(4):
        (pred / f"r{i}.json").write_text(calc_split(lab.receipt, lab.split).model_dump_json(), encoding="utf-8")
    res = main(["e2e", "--name", "e2e", "--gold", str(real / "labels"), "--system", f"app={pred}", "--gate", "e2e",
                "--who", "S5", "--manifest", str(out), "--out", str(tmp_path / "r.json"), "--B", "50",
                "--look-log", str(tmp_path / "looks.csv")], real_dir=real)
    assert res["sentences_by"] == {"ai": 2, "author": 2} and res["left_out_no_sentence"] == 1
    assert res["per_unit"]["sentence_by"] == ["ai", "ai", "author", "author"]
    assert "sentences: 2 written by the author, 2 AI-drafted" in capsys.readouterr().out


def test_ai_checked_labels_are_hashed_and_counted_apart(tmp_path, capsys):
    from aitra.eval.run import main

    real, out = tmp_path / "real", tmp_path / "m.json"
    _real(real, n=5)

    def edit(stem, **kw):
        p = real / "labels" / f"{stem}.json"
        rec = LabelRecord.model_validate_json(p.read_text(encoding="utf-8"))
        p.write_text(rec.model_copy(update=kw).model_dump_json(), encoding="utf-8")

    edit("r1", labeler="ai-checked")
    edit("r2", labeler="ai-checked", sentence=None, split=None, sentence_by=None)
    edit("r3", labeler="ai-draft")
    edit("r4", labeler=None)
    args = ["--root", str(real), "--batch", "A", "--out", str(out)]
    assert hash_test_set.main(args) == 2 and not out.exists()
    shown = capsys.readouterr().out
    assert "AI drafts not reviewed yet" in shown and "in the labeler: r3\n" in shown
    assert "do not say who checked them" in shown and "in the labeler: r4\n" in shown
    edit("r3", labeler="Phuoc")
    edit("r4", labeler="Phuoc")
    assert hash_test_set.main(args) == 0
    assert "LABELS: 3 of 5 scored bills checked by the author, 2 accepted on two matching AI" in capsys.readouterr().out
    m = json.loads(out.read_text(encoding="utf-8"))
    assert m["checked_by"] == {"r0": "author", "r1": "ai-checked", "r2": "ai-checked", "r3": "author", "r4": "author"}
    assert m["counts"]["scored_author_checked"] == 3 and m["counts"]["scored_ai_checked"] == 2

    for component, n in (("reader", {"author": 3, "ai-checked": 2}), ("e2e", {"author": 3, "ai-checked": 1})):
        pred = real / "predictions" / component / "app"
        pred.mkdir(parents=True)
        res = main([component, "--name", "x", "--gold", str(real / "labels"), "--system", f"app={pred}", "--gate",
                    component, "--who", "S5", "--manifest", str(out), "--out", str(tmp_path / f"{component}.json"),
                    "--B", "50", "--look-log", str(tmp_path / "looks.csv")], real_dir=real)
        assert res["labels_checked_by"] == n and len(res["per_unit"]["checked_by"]) == sum(n.values())
        assert f"gold labels: 3 checked by the author, {n['ai-checked']} accepted" in capsys.readouterr().out


def test_ai_checked_label_without_sentence_by_takes_it_from_the_committed_draw(tmp_path, capsys):
    """The drawn bills accepted as ai-checked were saved before ``sentence_by`` existed."""
    draw_file = hash_test_set.MANIFEST_DIR / "e2e-draw.json"
    if not draw_file.is_file():
        pytest.skip("results/ is not part of this checkout")
    draw = json.loads(draw_file.read_text(encoding="utf-8"))
    drawn = [e["stem"] for e in draw["drawn"]]
    real, out = tmp_path / "real", tmp_path / "m.json"
    _real(real, n=1)
    base = LabelRecord.model_validate_json((real / "labels" / "r0.json").read_text(encoding="utf-8"))

    def add(stem):
        rec = json.loads(base.model_copy(update={"image": f"{stem}.jpg", "labeler": "ai-checked"}).model_dump_json())
        del rec["sentence_by"]  # the key is absent, as in the drafted files
        (real / "images" / f"{stem}.jpg").write_bytes(stem.encode())
        (real / "labels" / f"{stem}.json").write_text(json.dumps(rec), encoding="utf-8")

    for stem in drawn:
        add(stem)
    args = ["--root", str(real), "--batch", "A", "--out", str(out)]
    assert hash_test_set.main(args) == 0
    m = json.loads(out.read_text(encoding="utf-8"))
    assert all(m["sentence_by"][s] == "ai" and m["checked_by"][s] == "ai-checked" for s in drawn)
    assert m["counts"]["scored_sentence_ai"] == 30 and m["counts"]["scored_sentence_by_missing"] == 0
    add("web999")  # not drawn: the origin is unknown, so the hash refuses
    capsys.readouterr()
    assert hash_test_set.main(args + ["--check"]) == 2 and "save: web999\n" in capsys.readouterr().out


def test_gate2_guard_lock_resume_and_status(tmp_path):
    import gate2_guard as g

    pred, log = tmp_path / "gate2", tmp_path / "looks.csv"
    kw = {"look_log": log}
    state = {"batch": "A", "n_ids": 2, "adapter_sha256": "abc", "budget": 768, "decoding": {"do_sample": False},
             "instruction_sha256": "i", "ocr_rules": "r1"}
    (pred / "ft").mkdir(parents=True)
    (pred / "ft" / "x.json").write_text("{}", encoding="utf-8")
    with pytest.raises(g.Refused, match="did not make: ft"):
        g.lock(pred, state, **kw)
    (pred / "ft" / "x.json").unlink()
    assert g.lock(pred, state, **kw) == "started" and g.lock(pred, state, **kw) == "resumed"
    with pytest.raises(g.Refused, match="budget differ"):  # a resume must be the same run
        g.lock(pred, {**state, "budget": 512}, **kw)

    (pred / "ids.txt").write_text("a\nb\n", encoding="utf-8")
    rec = lambda i: json.dumps({"id": i, "raw": "", "latency_s": 1.0})  # noqa: E731
    (pred / "ft" / "a.json").write_text(rec("a"), encoding="utf-8")
    assert g.status(pred, "finetuned") == (False, 1, 2)
    (pred / "ft" / "b.json").write_text('{"id": "b"', encoding="utf-8")  # cut mid-write
    assert g.status(pred, "finetuned") == (False, 1, 2)
    (pred / "ft" / "b.json").write_text(rec("b"), encoding="utf-8")
    cfg = {"adapter_sha256": "abc", "batch_size": 1, "n": 2, "budget": 768, "decoding": {"do_sample": False},
           "instruction_sha256": "i"}
    run = lambda c: json.dumps({"provenance": {"config": c}}) + "\n"  # noqa: E731
    (pred / "ft" / "_run.jsonl").write_text(run(cfg), encoding="utf-8")
    assert g.status(pred, "finetuned") == (True, 2, 2)
    (pred / "ft" / "_run.jsonl").write_text(run(cfg) + run({**cfg, "adapter_sha256": None}), encoding="utf-8")
    with pytest.raises(g.Refused, match="other settings"):
        g.status(pred, "finetuned")
    (pred / "ocr").mkdir()
    for i in "ab":
        (pred / "ocr" / f"{i}.json").write_text(rec(i), encoding="utf-8")
    ocr = {"rule_version": "r1", "gpu": True, "device": {"boxes_from_cache": 0}}
    (pred / "ocr" / "_run.jsonl").write_text(run(ocr), encoding="utf-8")
    with pytest.raises(g.Refused, match="other settings"):  # the OCR baseline is pinned to the CPU
        g.status(pred, "ocr_regex")

    looklog_main(["--who", "S1+S5", "--gate", "gate2", "--what", "eval:reader system=finetuned", "--look-log", str(log)])
    with pytest.raises(g.Refused, match="scoring started and crashed"):
        g.lock(pred, state, **kw)


def test_gate3_guard_lock_status_and_reset(tmp_path):
    import gate3_guard as g

    tsv = tmp_path / "s.tsv"
    tsv.write_text("id\titems\tsentence\tlabel\nt1\tA\tx\t1=A\n\nt2\tB\ty\t1=B\n", encoding="utf-8")
    assert g.row_ids(tsv) == ["t1", "t2"]
    pred, log = tmp_path / "gate3", tmp_path / "looks.csv"
    state = {"ids": ["t1", "t2"], "tsv": "s.tsv", "adapter": "ad", "decode": {"batch_size": 16, "max_new_tokens": 192}}
    assert g.lock(pred, state, log) == "started" and g.lock(pred, state, log) == "resumed"
    with pytest.raises(g.Refused, match="adapter differ"):
        g.lock(pred, {**state, "adapter": "other"}, log)

    line = lambda i: json.dumps({"id": i, "split": None, "raw": "", "latency_s": 0.1}) + "\n"  # noqa: E731
    meta = {"adapter": "ad", "tsv": "s.tsv", "n": 2, "done": 2, "batch_size": 16, "max_new_tokens": 192, "cpu_smoke": False, "limit": None,
            "stopped_early_by_time": False}
    write = lambda n, t: (pred / n).write_text(t, encoding="utf-8")  # noqa: E731
    assert g.status(pred, "finetuned") == ("not started", 0, 2)
    write("ft.jsonl", line("t1") + '{"id": "t2", "spl')  # killed while writing
    assert g.status(pred, "finetuned") == ("interrupted", 1, 2)
    assert g.reset(pred, "finetuned") == ["1-ft.jsonl"] and g.status(pred, "finetuned")[0] == "not started"
    assert "t1" in (pred / "partial" / "1-ft.jsonl").read_text(encoding="utf-8")  # kept, not deleted
    write("ft.jsonl", line("t1") + line("t2"))
    assert g.status(pred, "finetuned")[0] == "interrupted"  # the run never reached its end
    write("ft.meta.json", json.dumps(meta))
    assert g.status(pred, "finetuned") == ("complete", 2, 2)
    with pytest.raises(g.Refused, match="never predicted again"):
        g.reset(pred, "finetuned")
    write("ft.meta.json", json.dumps({**meta, "tsv": "dev.tsv"}))
    with pytest.raises(g.Refused, match="other settings"):
        g.status(pred, "finetuned")
    write("zs.jsonl", line("t1") + line("t2"))
    write("zs.meta.json", json.dumps({**meta, "adapter": "none"}))  # 192 tokens, but zero-shot is locked to 512
    with pytest.raises(g.Refused, match="other settings"):
        g.status(pred, "zeroshot")
    write("rules.jsonl", line("t1") + line("t2"))
    assert g.status(pred, "rules")[0] == "complete"
    write("rules.jsonl", line("t1") + line("t2") + line("zz"))
    with pytest.raises(g.Refused, match="not in the batch"):
        g.status(pred, "rules")

    looklog_main(["--who", "S3+S5", "--gate", "gate3", "--what", "eval:parser system=finetuned", "--look-log", str(log)])
    with pytest.raises(g.Refused, match="scoring started and crashed"):
        g.lock(pred, state, log)


def test_gate3_guard_pins_weights_and_adapter_config(tmp_path):
    import hashlib

    import gate3_guard as g

    tsv, man, ad = tmp_path / "s.tsv", tmp_path / "m.json", tmp_path / "ad"
    tsv.write_text("id\titems\tsentence\tlabel\nt1\tA\tx\t1=A\n", encoding="utf-8")
    man.write_text(json.dumps({"manifest_format": "aitra-test-manifest/1", "batch": "S", "list_sha256": "x",
                               "counts": {"sentence_rows": 1}}), encoding="utf-8")
    weights, config = (hashlib.sha256(b).hexdigest() for b in (b"w", b"c"))
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"adapter": str(ad), "adapter_model.safetensors": weights, "adapter_config.json": config}), encoding="utf-8")
    ad.mkdir()
    (ad / "adapter_model.safetensors").write_bytes(b"w")
    with pytest.raises(g.Refused, match="missing"):
        g.build_state(man, tsv, "HEAD", pins)
    (ad / "adapter_config.json").write_bytes(b"c")
    state = g.build_state(man, tsv, "HEAD", pins)
    assert state["ids"] == ["t1"] and state["adapter"] == str(ad)
    (ad / "adapter_config.json").write_bytes(b"changed")  # e.g. another rank or scaling
    with pytest.raises(g.Refused, match="does not match the hashes"):
        g.build_state(man, tsv, "HEAD", pins)

    from aitra.parser import infer  # the app and Gate 3 must use the same checkpoint
    if hasattr(infer, "FINAL_ADAPTER"):
        assert Path(json.loads(g.ADAPTER.read_text(encoding="utf-8"))["adapter"]) == infer.FINAL_ADAPTER


@pytest.mark.skipif(sys.platform != "win32", reason="the gate chains run in Windows PowerShell")
def test_chain_start_drops_only_a_pause_request_older_than_the_start(tmp_path):
    """A pause asked for while the chain was starting (it already held the lock) must count; an old one must not."""
    import os
    import subprocess
    import time

    common = Path(__file__).resolve().parents[1] / "scripts" / "gate_common.ps1"
    pause = tmp_path / "pause.request"

    def start(write_after_start: bool) -> bool:
        line = "'new' | Out-File -Encoding ascii $pauseFile; " if write_after_start else ""
        ps = (f"$dir = '{tmp_path}'; $Commit = 'x'; $DataRoot = '{tmp_path}'; . '{common}'; "
              f"Start-Sleep -Milliseconds 300; {line}Enter-Chain; if (Test-Path $pauseFile) {{ 'kept' }} else {{ 'dropped' }}")
        out = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                             capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr
        return out.stdout.strip().splitlines()[-1] == "kept"

    pause.write_text("old", encoding="ascii")
    old = time.time() - 60
    os.utime(pause, (old, old))
    assert not start(write_after_start=False)  # left over from an earlier run
    assert start(write_after_start=True)       # accepted after this chain started
    assert "chain started" in (tmp_path / "chain.log").read_text(encoding="utf-8")
