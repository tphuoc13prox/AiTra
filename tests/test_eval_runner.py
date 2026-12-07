"""Runner, manifest and look log on synthetic data in tmp folders (never the real set)."""

import json
import sys
from pathlib import Path

import pytest

from aitra.eval.labels import LabelRecord
from aitra.eval.looklog import read_looks
from aitra.eval.manifest import build_manifest, verify_manifest
from aitra.eval.run import main
from aitra.schema import Assignment, LineItem, Receipt, SplitInstruction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _receipt(i):
    return Receipt(items=[LineItem(name=f"Món {i}", amount=10000 * (i + 1)),
                          LineItem(name="Trà đá", quantity=2, unit_price=5000, amount=10000)],
                   total=10000 * (i + 1) + 10000)


def make_real(root: Path, n=12):
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for i in range(n):
        stem = f"20261207-{i:02d}"
        (root / "images" / f"{stem}.jpg").write_bytes(b"fake jpeg %d" % i)
        split = SplitInstruction(people=["A", "B"], assignments=[Assignment(item=0, people=["A"])])
        rec = LabelRecord(image=f"{stem}.jpg", receipt=_receipt(i), sentence="A ăn món 1", split=split,
                          exclude=(i == n - 1))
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
    assert hash_test_set.main(["--root", str(real), "--batch", "B", "--out", str(out_b),
                               "--exclude-manifest", str(out_a)]) == 0
    b = json.loads(out_b.read_text(encoding="utf-8"))
    assert [e["path"] for e in b["files"]] == ["images/late-01.jpg"]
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
