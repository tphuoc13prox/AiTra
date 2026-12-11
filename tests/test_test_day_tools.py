"""Day-of tools on synthetic data in tmp folders: hash --check, seen-by-Claude list, label checks,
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
        rec = LabelRecord(image=f"{stem}.jpg", receipt=r, sentence="câu", split=s, source="own")
        (root / "labels" / f"{stem}.json").write_text(rec.model_dump_json(), encoding="utf-8")


def test_check_writes_nothing_and_reports_stems(tmp_path, capsys):
    real, out = tmp_path / "real", tmp_path / "m.json"
    _real(real)
    args = ["--root", str(real), "--batch", "A", "--out", str(out)]
    assert hash_test_set.main(args + ["--check"]) == 0 and not out.exists()
    assert "check OK, nothing written" in capsys.readouterr().out

    (real / "seen_by_claude.txt").write_text("# pins seen on 8 Dec\nr1.jpg   # by the coordinator\n", encoding="utf-8")
    (real / "labels" / "r2.json").write_text(json.dumps({"label_format": "aitra-label/1"}), encoding="utf-8")
    lab = LabelRecord(image="r3.jpg", sentence="câu", source="web")  # scored, no receipt
    (real / "labels" / "r3.json").write_text(lab.model_dump_json(), encoding="utf-8")
    assert hash_test_set.main(args + ["--check"]) == 2 and not out.exists()
    shown = capsys.readouterr().out
    assert "seen_by_claude.txt are still scored" in shown and ": r1" in shown
    assert "do not match the label format" in shown and "r2" in shown
    assert "have no receipt" in shown and "r3" in shown

    rec = LabelRecord.model_validate_json((real / "labels" / "r0.json").read_text(encoding="utf-8"))
    for stem in ("r1", "r2", "r3"):  # Phuoc's fixes: exclude the seen photo, re-save, finish
        fixed = rec.model_copy(update={"image": f"{stem}.jpg", "exclude": stem == "r1",
                                       "exclude_reason": "seen-by-claude" if stem == "r1" else None})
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
