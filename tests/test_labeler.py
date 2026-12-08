"""Labeler server logic on dummy images in a tmp folder."""

import json
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "labeler"))
import server  # noqa: E402

from aitra.eval.labels import load_label  # noqa: E402

RECORD = {
    "receipt": {"merchant": "Quán thử", "items": [
        {"name": "Lẩu thái", "quantity": 1, "unit_price": None, "amount": 300000},
        {"name": "Bia", "quantity": 3, "unit_price": 20000, "amount": 60000}],
        "discount": 0, "service_fee": 0, "vat": 0, "vat_included": False, "total": 360000},
    "sentence": "An với Bình chia lẩu, bia An 2 Bình 1",
    "split": {"people": ["An", "Bình"], "assignments": [
        {"item": 1, "people": ["An", "Bình"], "weights": [2, 1]}], "default_people": None, "treats": []},
    "source": "web", "source_url": "https://example.test/pin/1",
}


def test_check_record_ok_and_warnings():
    rec, errors, warnings = server.check_record(RECORD, receipt_only=False)
    assert rec is not None and errors == [] and warnings == []
    bad = json.loads(json.dumps(RECORD))
    bad["receipt"]["total"] = 350000
    bad["split"]["assignments"][0]["item"] = 5
    rec, errors, warnings = server.check_record(bad, receipt_only=False)
    assert rec is None and any("item #6" in e for e in errors)
    assert any("total" in w for w in warnings)


def test_check_record_warns_on_missing_source():
    r = {k: v for k, v in RECORD.items() if k != "source"}
    assert any("no source" in w for w in server.check_record(r, receipt_only=False)[2])
    assert not any("source" in w for w in server.check_record(r, receipt_only=True)[2])
    r["source"] = "own"
    rec, errors, warnings = server.check_record(r, receipt_only=False)
    assert rec.source == "own" and warnings == []
    assert server.check_record({**r, "source": "pinterest"}, receipt_only=False)[0] is None


def test_check_record_requires_receipt_unless_excluded():
    assert server.check_record({}, False)[1]
    rec, errors, _ = server.check_record({"exclude": True, "exclude_reason": "not a bill"}, False)
    assert rec is not None and errors == []


def _serve(tmp_path, manifest_dir=None, drafts=None):
    imgs, labs = tmp_path / "images", tmp_path / "labels"
    imgs.mkdir(exist_ok=True)
    labs.mkdir(exist_ok=True)
    (imgs / "r01.jpg").write_bytes(b"\xff\xd8 dummy")
    (imgs / "r02.heic").write_bytes(b"x")
    store = server.Store(imgs, labs, drafts, manifest_dir)
    cfg = {"images": str(imgs), "labels": str(labs), "drafts": None, "receipt_only": False, "labeler": "test"}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(store, cfg))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_server_roundtrip(tmp_path):
    httpd, base = _serve(tmp_path)
    try:
        st = json.loads(urllib.request.urlopen(base + "/api/state").read())
        assert [i["stem"] for i in st["images"]] == ["r01"] and st["unsupported"] == ["r02.heic"]
        assert urllib.request.urlopen(base + "/").status == 200
        assert urllib.request.urlopen(base + "/image?stem=r01").read() == b"\xff\xd8 dummy"
        no_source = {k: v for k, v in RECORD.items() if k != "source"}
        code, res = _post(base + "/api/save", {"stem": "r01", "record": no_source})
        assert code == 200 and res["status"] == "partial" and any("no source" in w for w in res["warnings"])
        code, res = _post(base + "/api/save", {"stem": "r01", "record": RECORD})
        assert code == 200 and res["ok"] and res["status"] == "complete"
        lab = load_label(tmp_path / "labels" / "r01.json")
        assert lab.complete and lab.image == "r01.jpg" and lab.image_sha256 and lab.labeler == "test"
        code, _ = _post(base + "/api/save", {"stem": "../x", "record": RECORD})
        assert code == 404
    finally:
        httpd.shutdown()


def test_server_refuses_hashed_labels(tmp_path):
    from aitra.eval.manifest import build_manifest
    httpd, base = _serve(tmp_path)
    _post(base + "/api/save", {"stem": "r01", "record": RECORD})
    httpd.shutdown()
    mdir = tmp_path / "manifests"
    mdir.mkdir()
    (mdir / "manifest-A.json").write_text(json.dumps(build_manifest(tmp_path, "A")), encoding="utf-8")
    httpd, base = _serve(tmp_path, manifest_dir=mdir)
    try:
        code, res = _post(base + "/api/save", {"stem": "r01", "record": RECORD})
        assert code == 409 and not res["ok"]
        assert json.loads(urllib.request.urlopen(base + "/api/label?stem=r01").read())["locked"] is True
    finally:
        httpd.shutdown()


def test_bare_receipt_draft_is_loaded(tmp_path):
    drafts = tmp_path / "drafts"
    drafts.mkdir()
    (drafts / "r01.json").write_text(json.dumps(RECORD["receipt"]), encoding="utf-8")
    httpd, base = _serve(tmp_path, drafts=drafts)
    try:
        res = json.loads(urllib.request.urlopen(base + "/api/label?stem=r01").read())
        assert res["source"] == "draft" and res["record"]["receipt"]["total"] == 360000
    finally:
        httpd.shutdown()
