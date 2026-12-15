"""Runner, manifest and look log on synthetic data in tmp folders (never the real set)."""

import json
import sys
from pathlib import Path

import pytest

from aitra.eval.labels import LabelRecord
from aitra.eval.looklog import read_looks
from aitra.eval.manifest import build_manifest, verify_manifest
from aitra.eval.run import main
from aitra.schema import Assignment, LineItem, Receipt, SplitInstruction, Treat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _receipt(i):
    return Receipt(items=[LineItem(name=f"Món {i}", amount=10000 * (i + 1)),
                          LineItem(name="Trà đá", quantity=2, unit_price=5000, amount=10000)],
                   total=10000 * (i + 1) + 10000)


def _source(i):
    return "own" if i % 4 == 0 else "web"


def make_real(root: Path, n=12, source=_source):
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for i in range(n):
        stem = f"20261207-{i:02d}"
        (root / "images" / f"{stem}.jpg").write_bytes(b"fake jpeg %d" % i)
        split = SplitInstruction(people=["A", "B"], assignments=[Assignment(item=0, people=["A"])])
        src = source(i)
        rec = LabelRecord(image=f"{stem}.jpg", receipt=_receipt(i), sentence="A ăn món 1", split=split,
                          sentence_by="author", labeler="Phuoc", exclude=(i == n - 1), source=src,
                          source_url="https://example.test/pin/%d" % i if src == "web" else "")
        (root / "labels" / f"{stem}.json").write_text(rec.model_dump_json(), encoding="utf-8")
    return [f"20261207-{i:02d}" for i in range(n - 1)]


def write_preds(folder: Path, ids, good):
    folder.mkdir(parents=True)
    for k, stem in enumerate(ids):
        i = int(stem[-2:])
        r = _receipt(i)
        if k not in good:
            r.items[0].amount += 1  # one wrong line and wrong total
            r.total += 1
        (folder / f"{stem}.json").write_text(r.model_dump_json(), encoding="utf-8")


def test_manifest_build_and_verify(tmp_path):
    real = tmp_path / "real"
    ids = make_real(real)
    m = build_manifest(real, "A")
    assert m["ids"] == ids and m["counts"]["excluded"] == 1 and m["counts"]["files"] == 24
    assert verify_manifest(m) == []
    (real / "labels" / f"{ids[0]}.json").write_text("{}", encoding="utf-8")
    assert any("changed" in p for p in verify_manifest(m))


def test_manifest_records_source_without_urls(tmp_path):
    real = tmp_path / "real"
    ids = make_real(real)  # 11 scored: ids 0, 4, 8 own
    m = build_manifest(real, "A")
    c = m["counts"]
    assert (c["scored_own"], c["scored_web"], c["scored_source_missing"]) == (3, 8, 0)
    assert m["sources"][ids[0]] == "own" and m["sources"][ids[1]] == "web"
    img = {e["path"]: e for e in m["files"]}
    assert img[f"images/{ids[1]}.jpg"]["source"] == "web" and "source" not in img[f"labels/{ids[1]}.json"]
    assert "example.test" not in json.dumps(m)  # pin URLs stay in the label files
    m["files"][0]["source"] = "own" if m["files"][0].get("source") == "web" else "web"
    assert any("list_sha256" in p for p in verify_manifest(m))  # a hand-edited source is detected


def test_hash_script_blocks_missing_source_and_duplicates(tmp_path, capsys):
    import hash_test_set
    out = tmp_path / "m.json"
    real = tmp_path / "r1"
    make_real(real, n=4, source=lambda i: None if i == 1 else "web")
    assert hash_test_set.main(["--root", str(real), "--batch", "A", "--out", str(out)]) == 2
    assert not out.exists() and "no source" in capsys.readouterr().out

    real = tmp_path / "r3"
    make_real(real, n=6, source=lambda i: "web")
    assert hash_test_set.main(["--root", str(real), "--batch", "A", "--out", str(out)]) == 0
    assert "descriptive only" in capsys.readouterr().out  # 5 web < 10
    (real / "images" / "late.jpg").write_bytes(b"fake jpeg 0")  # re-download of a batch A image
    out_b = tmp_path / "mb.json"
    assert hash_test_set.main(["--root", str(real), "--batch", "B", "--out", str(out_b),
                               "--exclude-manifest", str(out)]) == 2
    assert "byte-identical" in capsys.readouterr().out and not out_b.exists()


def test_hash_script_batches(tmp_path, capsys):
    import hash_test_set
    real = tmp_path / "real"
    make_real(real, n=3)
    out_a = tmp_path / "manifest-A.json"
    assert hash_test_set.main(["--root", str(real), "--batch", "A", "--out", str(out_a)]) == 0
    assert "small-test-set" in capsys.readouterr().out
    assert hash_test_set.main(["--root", str(real), "--batch", "A", "--out", str(out_a)]) == 1  # no overwrite
    (real / "images" / "late-01.jpg").write_bytes(b"late")
    out_b = tmp_path / "manifest-B.json"
    args_b = ["--root", str(real), "--batch", "B", "--out", str(out_b), "--exclude-manifest", str(out_a)]
    assert hash_test_set.main(args_b) == 2 and not out_b.exists()  # image without a label
    assert "no label" in capsys.readouterr().out
    rec = LabelRecord(image="late-01.jpg", exclude=True, exclude_reason="unreadable")
    (real / "labels" / "late-01.json").write_text(rec.model_dump_json(), encoding="utf-8")
    assert hash_test_set.main(args_b) == 0  # an excluded label is enough
    b = json.loads(out_b.read_text(encoding="utf-8"))
    assert [e["path"] for e in b["files"]] == ["images/late-01.jpg", "labels/late-01.json"]
    assert b["excluded"] == ["late-01"] and b["ids"] == []
    assert hash_test_set.main(["--verify", str(out_a)]) == 0


def test_runner_synthetic(tmp_path):
    gold = tmp_path / "synth" / "labels"
    real_dir = tmp_path / "real_elsewhere"
    ids = make_real(gold.parent, n=31)
    gold = gold.parent / "labels"
    write_preds(tmp_path / "ft", ids, good=set(range(28)))
    write_preds(tmp_path / "zs", ids, good=set(range(5)))
    out = tmp_path / "res.json"
    res = main(["reader", "--name", "t", "--gold", str(gold), "--system", f"ft={tmp_path / 'ft'}",
                "--baseline", f"zs={tmp_path / 'zs'}", "--out", str(out), "--B", "2000"],
               look_log=tmp_path / "looks.csv", real_dir=real_dir)
    assert not res["real_test_set"] and res["n_units"] == 30  # excluded label skipped
    ft = res["systems"]["ft"]
    assert ft["total_match_rate"]["value"] == pytest.approx(28 / 30)
    assert ft["item_f1_strict"]["value"] == pytest.approx(58 / 60)
    assert res["pass_rule_met"]["zs"] is True
    assert "provenance" in json.loads(out.read_text(encoding="utf-8"))
    assert not (tmp_path / "looks.csv").exists()


def test_runner_missing_prediction_counts_as_failure(tmp_path):
    ids = make_real(tmp_path / "g", n=4)
    write_preds(tmp_path / "p", ids[:2], good={0, 1})
    res = main(["reader", "--name", "t", "--gold", str(tmp_path / "g" / "labels"), "--system", f"s={tmp_path / 'p'}",
                "--out", str(tmp_path / "r.json"), "--B", "500"], look_log=tmp_path / "l.csv",
               real_dir=tmp_path / "nowhere")
    assert res["missing_predictions"]["s"] == 1
    assert res["systems"]["s"]["parse_fail_rate"]["value"] == pytest.approx(1 / 3)


def test_runner_real_set_rules(tmp_path):
    real = tmp_path / "real"
    ids = make_real(real)
    man = tmp_path / "manifest-A.json"
    man.write_text(json.dumps(build_manifest(real, "A")), encoding="utf-8")
    write_preds(real / "predictions" / "gate2" / "ft", ids, good=set(range(10)))
    write_preds(real / "predictions" / "gate2" / "zs", ids, good=set())
    log = tmp_path / "looks.csv"
    base = ["reader", "--name", "g2", "--gold", str(real / "labels"),
            "--system", f"ft={real / 'predictions/gate2/ft'}", "--baseline", f"zs={real / 'predictions/gate2/zs'}",
            "--B", "500"]
    kw = dict(look_log=log, real_dir=real)

    with pytest.raises(SystemExit, match="--gate"):  # real path detected, gate/who/manifest required
        main(base + ["--out", str(tmp_path / "x.json")], **kw)

    full = base + ["--gate", "gate2", "--who", "S1+S5", "--manifest", str(man)]
    res = main(full + ["--out", str(tmp_path / "a.json")], **kw)
    assert res["real_test_set"] and res["manifest"]["batch"] == "A" and res["n_units"] == 11
    # per source (ADR-0003 1a): own = ids 0, 4, 8; both groups < 10 receipts, so descriptive only
    bysrc = res["by_source"]
    assert set(bysrc) == {"own", "web"} and bysrc["own"]["n_units"] == 3 and bysrc["web"]["n_units"] == 8
    assert bysrc["own"]["descriptive_only"] and bysrc["web"]["descriptive_only"]
    assert bysrc["web"]["systems"]["ft"]["total_match_rate"]["value"] == pytest.approx(7 / 8)  # id 10 wrong
    assert "zs" in res["pass_rule_met"] and "pooled" in res["pass_rule"]
    assert res["per_unit"]["source"].count("own") == 3
    assert "example.test" not in (tmp_path / "a.json").read_text(encoding="utf-8")
    looks = read_looks(log)
    assert len(looks) == 1 and looks[0]["gate"] == "gate2" and looks[0]["what"].startswith("eval:reader")

    with pytest.raises(SystemExit, match="once per gate"):
        main(full + ["--out", str(tmp_path / "b.json")], **kw)
    with pytest.raises(SystemExit, match="never overwritten"):
        main(full + ["--out", str(tmp_path / "a.json"), "--rerun-reason", "crash"], **kw)
    main(full + ["--out", str(tmp_path / "c.json"), "--rerun-reason", "crash before metrics"], **kw)
    assert "RERUN" in read_looks(log)[-1]["what"]

    # a file added after hashing is ignored; a changed hashed file blocks the run
    (real / "images" / "late.jpg").write_bytes(b"late")
    (real / "labels" / f"{ids[0]}.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="manifest check failed"):
        main(base + ["--gate", "gate2b", "--who", "S5", "--manifest", str(man), "--out", str(tmp_path / "d.json")], **kw)


def test_runner_parser_and_e2e(tmp_path):
    gold = tmp_path / "sent.jsonl"
    rows = []
    for i in range(20):
        split = SplitInstruction(people=["A", "B"], assignments=[Assignment(item=0, people=["A"])])
        rows.append({"id": f"s{i}", "items": ["Lẩu", "Bia"], "sentence": "...", "split": split.model_dump()})
    gold.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    pred = tmp_path / "pred.jsonl"
    wrong = SplitInstruction(people=["A", "B"]).model_dump()
    pred.write_text("\n".join(json.dumps({"id": r["id"], "prediction": r["split"] if i % 2 else wrong})
                              for i, r in enumerate(rows)), encoding="utf-8")
    res = main(["parser", "--name", "p", "--gold", str(gold), "--system", f"m={pred}", "--out",
                str(tmp_path / "p.json"), "--B", "500"], look_log=tmp_path / "l.csv", real_dir=tmp_path / "no")
    assert res["systems"]["m"]["exact_match"]["value"] == 0.5
    assert res["systems"]["m"]["item_assignment_acc"]["value"] == 0.75

    g = tmp_path / "amt.jsonl"
    p = tmp_path / "pamt.jsonl"
    g.write_text("\n".join(json.dumps({"id": f"b{i}", "amounts": {"A": 100000, "B": 50000}}) for i in range(10)),
                 encoding="utf-8")
    p.write_text("\n".join(json.dumps({"id": f"b{i}", "amounts": {"A": 100000 + 1000 * i, "B": 50000},
                                       "latency_s": 2.0 + i}) for i in range(10)), encoding="utf-8")
    res = main(["e2e", "--name", "e", "--gold", str(g), "--system", f"pipe={p}", "--out", str(tmp_path / "e.json"),
                "--B", "500"], look_log=tmp_path / "l.csv", real_dir=tmp_path / "no")
    m = res["systems"]["pipe"]
    assert m["bills_all_within_1000"]["value"] == 0.2  # i = 0, 1
    assert m["latency_median_s"]["value"] == pytest.approx(6.5)
    assert "by_source" not in res

    g.write_text("\n".join(json.dumps({"id": f"b{i}", "amounts": {"A": 100000, "B": 50000},
                                       "source": "own" if i < 2 else "web"}) for i in range(10)),
                 encoding="utf-8")
    res = main(["e2e", "--name", "e", "--gold", str(g), "--system", f"pipe={p}", "--out", str(tmp_path / "e2.json"),
                "--B", "500"], look_log=tmp_path / "l.csv", real_dir=tmp_path / "no")
    own, web = res["by_source"]["own"]["systems"]["pipe"], res["by_source"]["web"]["systems"]["pipe"]
    assert own["bills_all_within_1000"]["value"] == 1.0 and web["bills_all_within_1000"]["value"] == 0.0
    assert own["mean_abs_err_per_person_vnd"]["value"] == pytest.approx(250)  # errors 0, 0, 1000, 0
    assert web["latency_median_s"]["value"] == pytest.approx(7.5)


def test_hash_script_blocks_unpaired_and_unreadable_labels(tmp_path, capsys):
    import hash_test_set
    real = tmp_path / "real"
    ids = make_real(real, n=5)
    out = tmp_path / "m.json"
    args = ["--root", str(real), "--batch", "A", "--out", str(out)]
    (real / "labels" / "orphan.json").write_text("{}", encoding="utf-8")
    assert hash_test_set.main(args) == 2 and "no image" in capsys.readouterr().out
    (real / "labels" / "orphan.json").unlink()
    (real / "labels" / f"{ids[0]}.json").write_text("{not json", encoding="utf-8")
    assert hash_test_set.main(args) == 2 and "not valid JSON" in capsys.readouterr().out
    assert not out.exists()


def _e2e_labels(folder: Path):
    """Three labels: a treat with units, an excluded one, and a plain equal split."""
    folder.mkdir(parents=True)
    r = Receipt(items=[LineItem(name="Lẩu", amount=300000),
                       LineItem(name="Bia", quantity=4, unit_price=20000, amount=80000),
                       LineItem(name="Trà đá", quantity=2, amount=10000)], total=390000)
    # Bia by units An 3 / Bình 1; the rest equally; An pays Bình's Trà đá:
    # An 100000 + 60000 + 2 * 3333.33 = 166666.67, Bình 120000, Chi 103333.33
    # largest remainder to 1,000 with target 390,000 -> 167000 / 120000 / 103000
    s1 = SplitInstruction(people=["An", "Bình", "Chi"],
                          assignments=[Assignment(item=1, people=["An", "Bình"], units=[3, 1])],
                          treats=[Treat(payer="An", covers=["Bình"], items=[2])])
    r2 = Receipt(items=[LineItem(name="Cơm", amount=100000)], total=100000)
    s3 = SplitInstruction(people=["An", "Bình", "Chi"])  # 33333.33 each -> 34000 / 33000 / 33000
    recs = {"r0": LabelRecord(image="r0.jpg", receipt=r, sentence="...", split=s1, source="web"),
            "r1": LabelRecord(image="r1.jpg", exclude=True, exclude_reason="not a bill", source="web"),
            "r2": LabelRecord(image="r2.jpg", receipt=r2, sentence="...", split=s3, source="own")}
    for k, rec in recs.items():
        (folder / f"{k}.json").write_text(rec.model_dump_json(), encoding="utf-8")


def test_runner_e2e_gold_from_labels(tmp_path):
    _e2e_labels(tmp_path / "labels")
    pred = tmp_path / "pred.jsonl"
    rows = [{"id": "r0", "amounts": {"An": 167000, "bình": 120000, "Chi": 103000}, "latency_s": 3.0},
            {"id": "r2", "shares": [{"person": "An", "amount": 33000}, {"person": "Bình", "amount": 34000},
                                    {"person": "Chi", "amount": 33000}], "latency_s": 4.0}]
    pred.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    out = tmp_path / "e.json"
    res = main(["e2e", "--name", "e", "--gold", str(tmp_path / "labels"), "--system", f"pipe={pred}",
                "--out", str(out), "--B", "200"], look_log=tmp_path / "l.csv", real_dir=tmp_path / "no")
    assert res["n_units"] == 2 and res["per_unit"]["ids"] == ["r0", "r2"]  # excluded r1 skipped
    m = res["systems"]["pipe"]
    assert m["bills_all_within_1000"]["value"] == 1.0  # r2: 1,000 off for An and Bình, still within
    assert m["persons_within_1000"]["value"] == 1.0
    assert m["mean_abs_err_per_person_vnd"]["value"] == pytest.approx(2000 / 6)
    assert res["per_unit"]["source"] == ["web", "own"]
    gold_info = json.loads(out.read_text(encoding="utf-8"))["provenance"]["config"]["e2e_gold"]
    assert gold_info["calculator"] == "aitra.calc.split" and gold_info["rounding"] == "largest_remainder"
    assert len(gold_info["calc_sha256"]) == 64


def test_runner_e2e_gold_label_the_calculator_rejects(tmp_path):
    folder = tmp_path / "labels"
    folder.mkdir()
    r = Receipt(items=[LineItem(name="Bia", quantity=2, amount=40000)], total=40000)
    s = SplitInstruction(people=["An", "Bình"], assignments=[Assignment(item=0, people=["An"], units=[3])])
    (folder / "x.json").write_text(LabelRecord(image="x.jpg", receipt=r, sentence="...", split=s).model_dump_json(),
                                   encoding="utf-8")
    pred = tmp_path / "p"
    pred.mkdir()
    with pytest.raises(SystemExit, match="gold x"):
        main(["e2e", "--name", "e", "--gold", str(folder), "--system", f"pipe={pred}", "--out",
              str(tmp_path / "e.json"), "--B", "50"], look_log=tmp_path / "l.csv", real_dir=tmp_path / "no")


def test_runner_parser_tsv_and_sentence_batch(tmp_path, capsys):
    pytest.importorskip("aitra.data.splits.labeled_tsv")  # S3's loader; present once branches merge
    import hash_test_set
    real = tmp_path / "real"
    (real / "sentences").mkdir(parents=True)
    tsv = real / "sentences" / "test_sentences.tsv"
    rows = [["id", "items", "sentence", "label"],
            ["t1", "Lẩu | Bia", "A lẩu, bia chia đều", "1=A; nguoi=A,B"],
            ["t2", "Lẩu | Bia", "B bao", "bao=B; nguoi=A,B"]]
    tsv.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    man = tmp_path / "manifest-S.json"
    assert hash_test_set.main(["--root", str(real), "--batch", "S", "--subdirs", "sentences", "--out", str(man)]) == 0
    assert json.loads(man.read_text(encoding="utf-8"))["counts"]["sentence_rows"] == 2
    pred = real / "predictions" / "gate3" / "m"
    pred.mkdir(parents=True)
    (pred / "t1.json").write_text(json.dumps({"people": ["A", "B"], "assignments": [{"item": 0, "people": ["A"]}]}),
                                  encoding="utf-8")
    res = main(["parser", "--name", "g3", "--gold", str(tsv), "--system", f"m={pred}", "--gate", "gate3",
                "--who", "S3+S5", "--manifest", str(man), "--out", str(tmp_path / "g3.json"), "--B", "500"],
               look_log=tmp_path / "l.csv", real_dir=real)
    assert res["n_units"] == 2 and res["systems"]["m"]["exact_match"]["value"] == 0.5


def _tsv(path: Path, rows):
    header = [["id", "items", "sentence", "label"]]
    path.write_text("".join("\t".join(r) + "\n" for r in header + rows), encoding="utf-8")


def test_gate3_tsv_quantities_xn_suffix_else_one(tmp_path):
    pytest.importorskip("aitra.data.splits.labeled_tsv")
    from aitra.eval.metrics import canonical_split
    from aitra.eval.run import load_sentences_tsv

    tsv = tmp_path / "sent.tsv"
    _tsv(tsv, [["q1", "Bia Tiger x5 | Mực nướng", "Phước 2 bia, còn lại chia đều", "1=Phước:2; nguoi=Phước,Nam"],
               ["q2", "Phở bò | Trà đá", "Phước nửa phở", "1=Phước:0.5; nguoi=Phước,Nam"]])
    gold = load_sentences_tsv(tsv)
    assert gold["q1"][1] == [5.0, 1.0] and gold["q2"][1] == [1.0, 1.0]

    people = ["Phước", "Nam"]

    def frac(*w):
        return SplitInstruction(people=people, assignments=[Assignment(item=0, people=people, weights=list(w))])

    whole = SplitInstruction(people=people, assignments=[Assignment(item=0, people=["Phước"])])
    units2 = SplitInstruction(people=people, assignments=[Assignment(item=0, people=["Phước"], units=[2])])
    half = SplitInstruction(people=people, assignments=[Assignment(item=0, people=["Phước"], units=[0.5])])
    # x5 line: Phước 2 of 5 plus half of the other 3 = 0.7, Nam 0.3; not the whole line
    split, q = gold["q1"]
    assert canonical_split(split, q) == canonical_split(units2, q) == canonical_split(frac(0.7, 0.3), q)
    assert canonical_split(split, q) != canonical_split(whole, q)
    # no suffix = quantity 1: Phước 0.5 of the line plus half of the rest = 0.75, Nam 0.25
    split, q = gold["q2"]
    assert canonical_split(split, q) == canonical_split(half, q) == canonical_split(frac(0.75, 0.25), q)
    assert canonical_split(split, q) != canonical_split(whole, q)

    good, bad = tmp_path / "good", tmp_path / "bad"
    for folder, pred in ((good, {"q1": units2, "q2": half}), (bad, {"q1": whole, "q2": half})):
        folder.mkdir()
        for k, v in pred.items():
            (folder / f"{k}.json").write_text(v.model_dump_json(), encoding="utf-8")
    res = main(["parser", "--name", "g3q", "--gold", str(tsv), "--system", f"good={good}", "--baseline",
                f"bad={bad}", "--out", str(tmp_path / "r.json"), "--B", "200"],
               look_log=tmp_path / "l.csv", real_dir=tmp_path / "no")
    assert res["systems"]["good"]["exact_match"]["value"] == 1.0
    assert res["systems"]["bad"]["exact_match"]["value"] == 0.5


def test_hash_batch_s_refuses_rows_that_do_not_resolve(tmp_path, capsys):
    pytest.importorskip("aitra.data.splits.labeled_tsv")
    import hash_test_set
    real = tmp_path / "real"
    (real / "sentences").mkdir(parents=True)
    tsv = real / "sentences" / "test_sentences.tsv"
    ok_rows = [["t1", "Bia Tiger x5 | Mực nướng", "câu một bí mật", "1=Phước:2; nguoi=Phước,Nam"],
               ["t2", "Lẩu | Bia", "câu hai bí mật", "1=Phước:2,Nam:1; nguoi=Phước,Nam"]]  # ratio stays weights
    bad_rows = [["t3", "Phở bò | Trà đá", "câu ba bí mật", "1=Phước:2; nguoi=Phước,Nam"],  # forgot x2
                ["t4", "Phở bò", "câu bốn bí mật", "5=Phước; nguoi=Phước,Nam"]]  # item out of range
    _tsv(tsv, ok_rows + bad_rows)
    out = tmp_path / "manifest-S.json"
    args = ["--root", str(real), "--batch", "S", "--subdirs", "sentences", "--out", str(out)]
    assert hash_test_set.main(args) == 2 and not out.exists()
    printed = capsys.readouterr().out
    assert "row t3: item 1: one person counted 2" in printed and "row t4:" in printed
    assert "row t1" not in printed and "row t2" not in printed
    assert "bí mật" not in printed and "Phước" not in printed and "Phở" not in printed  # ids and reasons only
    _tsv(tsv, ok_rows + [["t3", "Phở bò x2 | Trà đá", "câu ba bí mật", "1=Phước:2; nguoi=Phước,Nam"]])
    assert hash_test_set.main(args) == 0 and out.exists()


def test_phuoc_checker_shows_label_errors_and_hash_does_not(tmp_path, capsys):
    pytest.importorskip("aitra.data.splits.labeled_tsv")
    import hash_test_set
    from aitra.data.splits.labeled_tsv import check
    real = tmp_path / "real"
    (real / "sentences").mkdir(parents=True)
    tsv = real / "sentences" / "test_sentences.tsv"
    _tsv(tsv, [["t1", "Lẩu | Bia", "câu một bí mật", "1=Phước; nguoi=Phước,Nam"],
               ["t2", "Phở bò", "câu hai bí mật", "7=Phước; nguoi=Phước,Nam"],  # item out of range
               ["t3", "Phở bò", "câu ba bí mật", "1=Phước,Khôi; nguoi=Phước,Nam"]])  # name not in nguoi=
    assert check(tsv) == 1
    shown = capsys.readouterr().out
    assert "row t2: label or items cannot be parsed: item 7 out of range" in shown
    assert "row t3:" in shown and "Khôi" in shown  # Phuoc sees what to fix
    assert "bí mật" not in shown and "row t1" not in shown  # never the sentence

    args = ["--root", str(real), "--batch", "S", "--subdirs", "sentences", "--out", str(tmp_path / "m.json")]
    assert hash_test_set.main(args) == 2
    hashed = capsys.readouterr().out
    assert "row t2: label or items cannot be parsed; run `python -m aitra.data.splits.labeled_tsv" in hashed
    assert "row t3:" in hashed
    assert "out of range" not in hashed and "Khôi" not in hashed and "Phước" not in hashed and "bí mật" not in hashed


def test_runner_gate3_load_error_does_not_quote_the_label(tmp_path):
    pytest.importorskip("aitra.data.splits.labeled_tsv")
    tsv = tmp_path / "sent.tsv"
    _tsv(tsv, [["s1", "Phở bò", "câu bí mật", "1=Phước,Khôi; nguoi=Phước,Nam"]])
    pred = tmp_path / "p"
    pred.mkdir()
    with pytest.raises(SystemExit) as exc:
        main(["parser", "--name", "x", "--gold", str(tsv), "--system", f"m={pred}", "--out",
              str(tmp_path / "r.json"), "--B", "50"], look_log=tmp_path / "l.csv", real_dir=tmp_path / "no")
    msg = str(exc.value)
    assert "does not load" in msg and "Khôi" not in msg and "Phước" not in msg
    assert exc.value.__cause__ is None and exc.value.__suppress_context__  # no chained traceback text


def test_gate3_rows_are_counted_by_who_wrote_them(tmp_path, capsys):
    import hash_test_set
    from aitra.eval.labels import sentence_writer

    assert [sentence_writer(i) for i in ("t001", "T-2", "p_3", "P4", "test", "q1", "s1", "")] == [
        "ai", "ai", "author", "author", None, None, None, None]
    real = tmp_path / "real"
    (real / "sentences").mkdir(parents=True)
    tsv = real / "sentences" / "test_sentences.tsv"
    rows = [[f"t{i:03d}", "Lẩu | Bia", "câu bí mật", "1=A; nguoi=A,B"] for i in range(1, 5)]
    rows += [[f"p{i:03d}", "Lẩu | Bia", "câu bí mật", "bao=B; nguoi=A,B"] for i in range(1, 3)]
    man = tmp_path / "manifest-S.json"
    args = ["--root", str(real), "--batch", "S", "--subdirs", "sentences", "--out", str(man)]
    _tsv(tsv, rows + [["x9", "Lẩu", "câu bí mật", "1=A; nguoi=A,B"]])
    assert hash_test_set.main(args) == 2 and not man.exists()
    assert "1 rows have an id that does not say who wrote the sentence" in capsys.readouterr().out
    _tsv(tsv, rows)
    assert hash_test_set.main(args) == 0
    shown = capsys.readouterr().out
    assert "GATE 3 SENTENCES: 4 drafted by an AI model (t…), 2 written by the author (p…)" in shown and "bí mật" not in shown
    c = json.loads(man.read_text(encoding="utf-8"))["counts"]
    assert (c["sentence_rows"], c["sentence_rows_ai"], c["sentence_rows_author"]) == (6, 4, 2)

    good = {"people": ["A", "B"], "assignments": [{"item": 0, "people": ["A"]}]}
    folders = {}
    for name, ids in (("ft", ["t001", "t002", "t003", "t004"]), ("rules", ["t001"])):  # right on these rows only
        folders[name] = real / "predictions" / "gate3" / name
        folders[name].mkdir(parents=True)
        for i in ids:
            (folders[name] / f"{i}.json").write_text(json.dumps(good), encoding="utf-8")

    def run(out):
        return main(["parser", "--name", "g3", "--gold", str(tsv), "--system", f"ft={folders['ft']}", "--baseline",
                     f"rules={folders['rules']}", "--gate", "gate3", "--who", "S3+S5", "--manifest", str(man),
                     "--out", str(tmp_path / out), "--B", "200"], look_log=tmp_path / f"{out}.csv", real_dir=real)

    res = run("a.json")
    assert res["sentences_by"] == {"ai": 4, "author": 2} and res["per_unit"]["sentence_by"][-1] == "author"
    part = res["by_sentence_writer"]["author"]
    assert part["n_units"] == 2 and part["descriptive_only"] and part["systems"]["ft"]["exact_match"]["value"] == 0.0
    assert res["n_units"] == 6 and res["systems"]["ft"]["exact_match"]["value"] == pytest.approx(4 / 6)  # pooled
    shown = capsys.readouterr().out
    assert "sentences: 2 written by the author, 4 AI-drafted" in shown
    assert "[sentences by author n=2 (descriptive only)] ft: exact_match = 0.000" in shown

    _tsv(tsv, rows[:4])  # no author-written rows: counts only, no extra row
    man.unlink()
    assert hash_test_set.main(args) == 0
    res = run("b.json")
    assert res["sentences_by"] == {"ai": 4} and "by_sentence_writer" not in res


def test_parser_breakdown_by_speaker_is_descriptive(tmp_path, capsys):
    tsv = tmp_path / "s.tsv"
    rows = [[f"t{i}", "Lẩu | Bia", "câu bí mật", "1=Tôi; nguoi=Tôi,B"] for i in range(1, 13)]
    rows += [[f"t{i}", "Lẩu | Bia", "câu bí mật", "1=A; nguoi=A,B"] for i in range(13, 16)]
    _tsv(tsv, rows)
    pred = tmp_path / "ft"
    pred.mkdir()
    for r in rows:  # writes the speaker as typed, so every speaker row is wrong
        who = "A" if int(r[0][1:]) >= 13 else "tui"
        (pred / f"{r[0]}.json").write_text(json.dumps({"people": [who, "B"], "assignments": [{"item": 0, "people": [who]}]}),
                                           encoding="utf-8")

    def run(out):
        return main(["parser", "--name", "x", "--gold", str(tsv), "--system", f"ft={pred}", "--baseline", f"b={pred}",
                     "--out", str(tmp_path / out), "--B", "100"], look_log=tmp_path / "l.csv", real_dir=tmp_path / "no")

    res = run("a.json")
    part = res["by_speaker"]
    assert {k: v["n_units"] for k, v in part.items()} == {"speaker": 12, "no_speaker": 3}
    assert all(v["descriptive_only"] for v in part.values())  # also with 10 or more sentences
    assert part["speaker"]["systems"]["ft"]["exact_match"]["value"] == 0.0
    assert part["no_speaker"]["systems"]["ft"]["exact_match"]["value"] == 1.0
    assert res["systems"]["ft"]["exact_match"]["value"] == pytest.approx(3 / 15)  # pooled: decides
    assert "[gold has Tôi n=12 (descriptive only)] ft: exact_match = 0.000" in capsys.readouterr().out
    _tsv(tsv, rows[12:])
    assert "by_speaker" not in run("b.json")
