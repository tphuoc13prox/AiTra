"""The end-to-end chain's predictor and guard, on made-up data with the app's stub engines (CPU only)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from aitra.eval import e2e_predict
from aitra.eval.labels import LabelRecord
from aitra.schema import LineItem, Receipt, SplitInstruction

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e2e_guard  # noqa: E402


def _png() -> bytes:  # 1x1 white pixel; the stub reader never opens it
    return bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c4944415408d763f8ffff3f0005fe02fea7d6a4b80000000049454e44ae426082")


def _real(tmp: Path, n: int = 4, no_sentence: tuple[int, ...] = (3,)) -> tuple[Path, Path, list[str]]:
    images, labels = tmp / "real" / "images", tmp / "real" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    r = Receipt(items=[LineItem(name="Phở bò", amount=50000), LineItem(name="Trà đá", amount=10000)], total=60000)
    ids = []
    for k in range(n):
        i = f"web{k:03d}"
        ids.append(i)
        (images / f"{i}.png").write_bytes(_png())
        has = k not in no_sentence
        lab = LabelRecord(image=f"{i}.png", receipt=r, source="web", labeler="Phuoc",
                          sentence="An, Bình chia đều" if has else None,
                          split=SplitInstruction(people=["An", "Bình"]) if has else None,
                          sentence_by="ai" if has else None)
        (labels / f"{i}.json").write_text(lab.model_dump_json(), encoding="utf-8")
    return images, labels, ids


def _warmup(tmp: Path) -> Path:
    root = tmp / "syn"
    for d in ("splits", "labels", "images"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "splits" / "dev.txt").write_text("d0\n", encoding="utf-8")
    r = Receipt(items=[LineItem(name="Cơm tấm", amount=40000)], total=40000)
    (root / "labels" / "d0.json").write_text(r.model_dump_json(), encoding="utf-8")
    (root / "images" / "d0.jpg").write_bytes(_png())
    return root


@pytest.fixture
def stubs(monkeypatch):
    monkeypatch.setenv("AITRA_READER", "stub")
    monkeypatch.setenv("AITRA_PARSER", "stub")


def _run(tmp: Path, ids: list[str], images: Path, labels: Path, *extra: str) -> int:
    (tmp / "ids.txt").write_text("".join(i + "\n" for i in ids), encoding="utf-8")
    return e2e_predict.main(["--ids", str(tmp / "ids.txt"), "--images", str(images), "--labels", str(labels),
                             "--out", str(tmp / "pred" / "e2e.jsonl"), "--warmup-root", str(_warmup(tmp)), *extra])


def test_every_bill_gets_one_line_with_latency_and_a_meta_file(tmp_path, stubs):
    images, labels, ids = _real(tmp_path)
    assert _run(tmp_path, ids[:3], images, labels) == 0
    out = tmp_path / "pred" / "e2e.jsonl"
    recs = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in recs] == ids[:3]
    assert all(r["latency_s"] >= 0 and ("result" in r or "error" in r) for r in recs)
    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))["provenance"]["config"]
    assert meta["ids"] == 3 and meta["chains"] == {"reader": ["stub"], "parser": ["stub", "rules"]}
    assert meta["resumed"] is False


def test_a_bill_without_a_sentence_is_refused_before_anything_runs(tmp_path, stubs):
    images, labels, ids = _real(tmp_path)
    with pytest.raises(SystemExit, match="not an end-to-end bill"):
        _run(tmp_path, ids, images, labels)
    assert not (tmp_path / "pred" / "e2e.jsonl").exists()


def test_stop_file_then_resume_keeps_written_bills_and_drops_a_torn_line(tmp_path, stubs):
    images, labels, ids = _real(tmp_path)
    stop = tmp_path / "pause.request"
    stop.write_text("x", encoding="utf-8")
    assert _run(tmp_path, ids[:3], images, labels, "--stop-file", str(stop)) == 7
    out = tmp_path / "pred" / "e2e.jsonl"
    assert out.read_text(encoding="utf-8") == "" and not out.with_suffix(".meta.json").exists()
    stop.unlink()
    with pytest.raises(SystemExit, match="use --resume"):
        _run(tmp_path, ids[:3], images, labels)
    out.write_text(json.dumps({"id": ids[0], "latency_s": 1.0, "error": "read", "message": "x"}) + "\n{\"id\": \"web0",
                   encoding="utf-8")
    assert _run(tmp_path, ids[:3], images, labels, "--resume") == 0
    recs = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in recs] == ids[:3] and recs[0]["latency_s"] == 1.0
    assert json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))["provenance"]["config"]["resumed"]


def _manifest(tmp: Path, ids: list[str], with_sentence: list[str]) -> Path:
    m = {"manifest_format": "aitra-test-manifest/1", "batch": "A", "ids": ids, "list_sha256": "0" * 64,
         "sentence_by": {i: "ai" for i in with_sentence}, "files": []}
    p = tmp / "manifest-A.json"
    p.write_text(json.dumps(m), encoding="utf-8")
    return p


def test_guard_bills_are_the_labelled_ones_and_must_match_the_manifest(tmp_path):
    _, labels, ids = _real(tmp_path)
    m = json.loads(_manifest(tmp_path, ids, ids[:3]).read_text(encoding="utf-8"))
    assert e2e_guard.e2e_ids(m, labels) == ids[:3]
    m["sentence_by"] = {i: "ai" for i in ids[:2]}
    with pytest.raises(e2e_guard.Refused, match="3 labels have a sentence"):
        e2e_guard.e2e_ids(m, labels)


def test_guard_lock_then_status(tmp_path, monkeypatch):
    _, labels, ids = _real(tmp_path)
    look = tmp_path / "looks.csv"
    state = {"batch": "A", "ids": ids[:3], "reader_adapter": "R", "parser_adapter": "P",
             "chains": {"reader": "vlm,ocr", "parser": "llm"}}
    pred = tmp_path / "pred"
    assert e2e_guard.lock(pred, state, look) == "started"
    assert (pred / "ids.txt").read_text(encoding="utf-8").split() == ids[:3]
    assert e2e_guard.lock(pred, state, look) == "resumed"
    with pytest.raises(e2e_guard.Refused, match="chains differ"):
        e2e_guard.lock(pred, {**state, "chains": {"reader": "ocr", "parser": "llm"}}, look)
    assert e2e_guard.status(pred) == ("not started", 0, 3)
    (pred / "e2e.jsonl").write_text("".join(json.dumps({"id": i, "latency_s": 1}) + "\n" for i in ids[:2]), encoding="utf-8")
    assert e2e_guard.status(pred) == ("interrupted", 2, 3)
    with (pred / "e2e.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"id": ids[2], "latency_s": 1}) + "\n")
    assert e2e_guard.status(pred)[0] == "interrupted"  # no meta yet
    cfg = {"ids": 3, "reader_adapter_env": "R", "parser_adapter_env": "P",
           "chains": {"reader": ["vlm", "ocr"], "parser": ["llm", "rules"]}}
    (pred / "e2e.meta.json").write_text(json.dumps({"provenance": {"config": cfg}}), encoding="utf-8")
    assert e2e_guard.status(pred) == ("complete", 3, 3)
    cfg["parser_adapter_env"] = "other"
    (pred / "e2e.meta.json").write_text(json.dumps({"provenance": {"config": cfg}}), encoding="utf-8")
    with pytest.raises(e2e_guard.Refused, match="other settings"):
        e2e_guard.status(pred)


def test_guard_refuses_predictions_it_did_not_make(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    (pred / "e2e.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(e2e_guard.Refused, match="did not make"):
        e2e_guard.lock(pred, {"ids": []}, tmp_path / "looks.csv")


def test_guard_pins_the_parser_adapter_of_gate3(tmp_path):
    ad = tmp_path / "ad"
    ad.mkdir()
    for n in e2e_guard.PARSER_FILES:
        (ad / n).write_bytes(n.encode())
    pj = tmp_path / "gate3_adapter.json"
    pj.write_text(json.dumps({"adapter": str(ad), **{n: hashlib.sha256(n.encode()).hexdigest() for n in e2e_guard.PARSER_FILES}}),
                  encoding="utf-8")
    _, labels, ids = _real(tmp_path)
    man = _manifest(tmp_path, ids, ids[:3])
    reader = tmp_path / "reader"
    reader.mkdir()
    (reader / "w").write_bytes(b"w")
    from aitra.reader.infer import _dir_sha256
    rsha = _dir_sha256(reader)
    monkey_tree = lambda c: "tree"  # noqa: E731
    orig = e2e_guard.src_tree
    e2e_guard.src_tree = monkey_tree
    try:
        s = e2e_guard.build_state(man, labels, "c", reader, rsha, {"reader": "vlm,ocr", "parser": "llm"}, pj)
        assert s["ids"] == ids[:3] and s["parser_adapter"] == str(ad)
        with pytest.raises(e2e_guard.Refused, match="not the frozen"):
            e2e_guard.build_state(man, labels, "c", reader, "0" * 64, {}, pj)
        (ad / "adapter_config.json").write_bytes(b"changed")
        with pytest.raises(e2e_guard.Refused, match="does not match"):
            e2e_guard.build_state(man, labels, "c", reader, rsha, {}, pj)
    finally:
        e2e_guard.src_tree = orig


def test_a_model_that_does_not_load_stops_the_run_before_any_bill(tmp_path, monkeypatch):
    from aitra.app import interfaces
    from aitra.app.models import Engine, ModelManager

    class Down(Engine):
        is_model = True
        loaded = False

    def fake_engines():
        return interfaces.Engines([Down("vlm", fn=lambda p: None)], [Engine("rules", fn=lambda s, i: None)], ModelManager())

    monkeypatch.setattr(interfaces, "engines_from_env", fake_engines)
    images, labels, ids = _real(tmp_path)
    assert _run(tmp_path, ids[:3], images, labels) == 4
    out = tmp_path / "pred" / "e2e.jsonl"
    assert not out.exists() or out.read_text(encoding="utf-8") == ""


def test_engine_counts_print_counts_only(tmp_path, capsys):
    import e2e_engines

    f = tmp_path / "e2e.jsonl"
    recs = [{"id": "web001", "engines": {"reader": "vlm", "parser": "llm"}, "result": {"shares": [{"person": "An", "amount": 1}]}},
            {"id": "web002", "engines": {"reader": "ocr", "parser": "rules"}},
            {"id": "web003", "engines": {"reader": "vlm", "parser": "rules"}},
            {"id": "web004", "error": "read", "message": "Không đọc được"}]
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    assert e2e_engines.main([str(f)]) == 0
    out = capsys.readouterr().out
    assert "bills: 4" in out and "reader: ocr 1, vlm 2" in out and "parser: llm 1, rules 2" in out
    assert "failed at: read 1" in out
    assert "web00" not in out and "An" not in out and "Không" not in out
