from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aitra.app.interfaces import Engines, ParseError, ReadError, engines_from_env
from aitra.app.main import create_app
from aitra.app.stubs import DEMO_RECEIPTS, parse_split, read_receipt
from aitra.schema import Assignment, LineItem, Receipt, SplitInstruction

JPEG = b"\xff\xd8\xff\xe0fake-jpeg"


@pytest.fixture
def client():
    return TestClient(create_app(engines_from_env()))


def test_index_and_health(client):
    r = client.get("/")
    assert r.status_code == 200 and "AiTra" in r.text
    h = client.get("/api/health").json()
    assert (h["ok"], h["reader"], h["parser"]) == (True, "stub", "rules")
    assert [e["name"] for e in h["parsers"]] == ["rules"] and h["models"]["loaded"] == []


def test_demo_bills_check(client):
    names = [d["name"] for d in client.get("/api/demo").json()]
    assert set(names) == set(DEMO_RECEIPTS)
    assert client.get("/api/demo/lau").json()["check"]["ok"]
    assert client.get("/api/demo/pho").json()["check"]["ok"]
    assert client.get("/api/demo/nope").status_code == 404


def test_fix_a_line_flow(client):
    # Upload -> stub reader returns a bill with one misread line.
    r = client.post("/api/read", files={"image": ("bill.jpg", JPEG, "image/jpeg")}).json()
    assert not r["check"]["ok"]
    top = r["check"]["suspects"][0]
    assert (top["field"], top["index"], top["suggested"]) == ("item", 1, 150_000)
    assert set(r["timings_ms"]) == {"read", "load", "check"}
    assert r["engine"] == "stub" and r["review"] == "fix_one"

    # The user accepts the suggestion; the page re-checks.
    receipt = r["receipt"]
    receipt["items"][top["index"]]["amount"] = top["suggested"]
    assert client.post("/api/check", json=receipt).json()["ok"]

    # Then splits with a sentence.
    s = client.post(
        "/api/split", json={"receipt": receipt, "sentence": "Phước, Khôi, Nam, Linh chia đều, Nam bao"}
    ).json()
    assert s["check"]["ok"] and s["engine"] == "rules"
    assert set(s["timings_ms"]) == {"parse", "load", "calc"}
    assert s["instruction"]["people"] == ["Phước", "Khôi", "Nam", "Linh"]
    amounts = {x["person"]: x["amount"] for x in s["result"]["shares"]}
    assert amounts == {"Phước": 0, "Khôi": 0, "Nam": 567_000, "Linh": 0}


def test_split_uses_largest_remainder_only(client):
    receipt = Receipt(items=[LineItem(name="Bánh xèo", amount=100_000)], total=100_000).model_dump()
    body = {"receipt": receipt, "sentence": "Phước, Khôi, Nam chia đều"}
    for b in (body, body | {"rounding": "nearest"}):  # a client cannot pick another policy
        res = client.post("/api/split", json=b).json()["result"]
        assert res["rounding_diff"] == 0
        assert {s["person"]: s["amount"] for s in res["shares"]} == {"Phước": 33_000, "Khôi": 34_000, "Nam": 33_000}
    assert 'id="rounding"' not in client.get("/").text


def test_read_rejects_empty_upload(client):
    assert client.post("/api/read", files={"image": ("x.jpg", b"", "image/jpeg")}).status_code == 422


def test_upload_is_deleted_after_reading():
    seen: list[Path] = []

    def reader(path: Path) -> Receipt:
        assert path.exists() and path.read_bytes() == JPEG
        seen.append(path)
        return read_receipt(path)

    app = create_app(Engines.of(reader, parse_split, "test", "stub"))
    TestClient(app).post("/api/read", files={"image": ("bill.png", JPEG, "image/png")})
    assert seen and seen[0].suffix == ".png" and not seen[0].exists()


def test_engine_errors_become_422():
    def bad_reader(path):
        raise ReadError("Ảnh mờ quá")

    def bad_parser(sentence, items):
        return SplitInstruction(people=["A"], assignments=[Assignment(item=5, people=["A"])])

    c = TestClient(create_app(Engines.of(bad_reader, bad_parser, "x", "y")))
    r = c.post("/api/read", files={"image": ("b.jpg", JPEG, "image/jpeg")})
    assert r.status_code == 422 and r.json()["detail"] == "Ảnh mờ quá"
    receipt = DEMO_RECEIPTS["lau"][1].model_dump()
    r = c.post("/api/split", json={"receipt": receipt, "sentence": "A trả"})
    assert r.status_code == 422 and "item 5" in r.json()["detail"]


def test_parser_needs_a_name(client):
    receipt = DEMO_RECEIPTS["lau"][1].model_dump()
    r = client.post("/api/split", json={"receipt": receipt, "sentence": "chia đều nha"})
    assert r.status_code == 422 and "tên" in r.json()["detail"]
    with pytest.raises(ParseError):
        parse_split("Chia đều", [])


def test_engines_from_env_chains(monkeypatch):
    monkeypatch.setenv("AITRA_PARSER", "aitra.app.stubs:parse_split")
    monkeypatch.setenv("AITRA_READER", "stub,ocr")
    monkeypatch.setenv("AITRA_GPU_BUDGET_GIB", "4")
    e = engines_from_env()
    assert [x.name for x in e.parsers] == ["aitra.app.stubs:parse_split", "rules"]  # rules always last
    assert [x.name for x in e.readers] == ["stub", "ocr"] and e.models.budget_gib == 4
    assert not any(x.loaded for x in e.readers + e.parsers)  # nothing imported at startup
    assert e.parsers[0]("A, B chia đều", []) is not None and e.parsers[0].loaded
    for bad in ("no-colon", "aitra.nope:fn"):
        monkeypatch.setenv("AITRA_READER", bad)
        with pytest.raises(ValueError):
            engines_from_env()
