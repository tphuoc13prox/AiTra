from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aitra.app.interfaces import Engines, ParseError, ReadError, engines_from_env
from aitra.app.main import create_app
from aitra.app.names import check_names
from aitra.app.stubs import DEMO_RECEIPTS, parse_split, read_receipt
from aitra.schema import Assignment, LineItem, Receipt, SplitInstruction

JPEG = b"\xff\xd8\xff\xe0fake-jpeg"


@pytest.fixture
def client():
    return TestClient(create_app(engines_from_env()))


def test_index_and_health(client):
    r = client.get("/")
    assert r.status_code == 200 and "AiTra" in r.text and 'src="/app.js?v=' in r.text
    js = client.get("/app.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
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
    assert 'id="rounding"' not in client.get("/").text and "rounding:" not in client.get("/app.js").text


def test_split_refuses_a_bill_that_does_not_add_up_unless_accepted(client):
    body = {"receipt": DEMO_RECEIPTS["lau-doc-sai"][1].model_dump(), "sentence": "Phước, Khôi chia đều"}
    r = client.post("/api/split", json=body)
    assert r.status_code == 409 and r.json()["check"]["suspects"][0]["suggested"] == 150_000
    r = client.post("/api/split", json=body | {"accept_mismatch": True})
    assert r.status_code == 200 and not r.json()["check"]["ok"]


def test_split_with_a_corrected_instruction(client):
    receipt = DEMO_RECEIPTS["lau"][1].model_dump()
    s = client.post("/api/split", json={"receipt": receipt, "sentence": "Phước lẩu thái, Khôi bia tiger, còn lại chia đều Phước, Khôi, Nam"}).json()
    assert s["by_rules"] and s["engine"] == "rules"
    fixed = s["instruction"] | {"default_people": None}  # the rules gave the rest to Phước alone
    r = client.post("/api/split", json={"receipt": receipt, "instruction": fixed}).json()
    assert r["engine"] == "user" and not r["by_rules"] and r["attempts"] == []
    assert {x["person"]: x["amount"] for x in r["result"]["shares"]} == {"Phước": 385_000, "Khôi": 171_000, "Nam": 11_000}
    assert client.post("/api/split", json={"receipt": receipt}).status_code == 422
    assert client.post("/api/split", json={"receipt": receipt, "sentence": "A", "instruction": fixed}).status_code == 422
    bad = fixed | {"assignments": [{"item": 9, "people": ["Nam"]}]}
    assert client.post("/api/split", json={"receipt": receipt, "instruction": bad}).status_code == 422


@pytest.mark.parametrize("sentence, people, missing, invented", [
    ("Phước lẩu thái, Khôi bia, còn lại chia đều", ["Phước", "Khôi"], [], []),
    ("Phước, Khôi chia đều, Hoàng Linh trả Bia Tiger", ["Phước", "Khôi"], ["Hoàng Linh"], []),
    ("Hôm nay Phước bao, Mình với Khôi ăn lẩu", ["Phước", "Khôi", "Tôi"], [], []),  # keywords, self
    ("Minh và Bảo chia đều", ["Minh"], ["Bảo"], []),  # names that are keywords without diacritics
    ("phước, khôi chia đều", ["Phước", "Khôi"], [], []),
    ("Phước, Khôi chia đều", ["Phước", "Khôi", "Nam"], [], ["Nam"]),
    ("4 người chia đều", ["Người 1", "Người 2"], [], []),
])
def test_check_names(sentence, people, missing, invented):
    r = check_names(sentence, SplitInstruction(people=people), ["Lẩu Thái hải sản", "Bia Tiger"])
    assert (r.missing, r.invented) == (missing, invented)


def test_rest_given_to_one_of_the_listed_names_is_flagged():
    # everyone has a line, so only this check sees that the rest went to Phước alone. The keyword rules
    # made this mistake before the 16 Dec fix; any parser still may.
    sentence = "Phước lẩu thái, Khôi bia tiger, Nam nước ngọt, còn lại chia đều Phước, Khôi, Nam"
    wrong = SplitInstruction(people=["Phước", "Khôi", "Nam"], default_people=["Phước"],
                             assignments=[Assignment(item=i, people=[p]) for i, p in enumerate(["Phước", "Khôi", "Nam"])])
    r = check_names(sentence, wrong, ["Lẩu Thái hải sản", "Bia Tiger", "Nước ngọt"])
    assert (r.shared, r.shared_rest) == (["Phước", "Khôi", "Nam"], True)


@pytest.mark.parametrize("sentence, shared, rest", [
    # the keyword rules read these right since the 16 Dec fix, so there is nothing to flag
    ("Phước lẩu thái, Khôi bia tiger, Nam nước ngọt, còn lại chia đều Phước, Khôi, Nam", [], False),
    ("còn lại chia đều cho Phước, Khôi và Nam nha, Linh uống bia tiger", [], False),
    ("Lẩu thái chia đều Phước, Khôi, Nam, còn Linh uống bia tiger", [], False),  # about the Lẩu line: see below
    ("chia đều Phước, Khôi, Nam", [], False),
    ("Phước, Khôi, Nam chia đều, Nam bao", [], False),
    ("Phước lẩu thái, Khôi bia tiger, còn lại chia đều", [], False),
    ("chia đều Phước, Khôi, Nam bao", [], False),
])
def test_names_listed_after_share(client, sentence, shared, rest):
    receipt = DEMO_RECEIPTS["lau"][1].model_dump()
    names = client.post("/api/split", json={"receipt": receipt, "sentence": sentence}).json()["names"]
    assert (names["shared"], names["shared_rest"]) == (shared, rest)


@pytest.mark.parametrize("sentence, said", [
    ("Phước lẩu thái, Khôi bia tiger, Nam ăn chung lẩu", False),
    ("Phước lẩu thái, còn lại chia đều", True),
    ("Phuoc lau thai, con lai chia deu", True),
    ("Phước lẩu thái, còn Khôi bia tiger", False),
])
def test_rest_said(sentence, said):
    assert check_names(sentence, SplitInstruction(people=["Phước", "Khôi"]), ["Lẩu thái"]).rest_said is said


def test_ledger_endpoint(client):
    def saved(name, sentence, payments):
        receipt = DEMO_RECEIPTS[name][1].model_dump()
        s = client.post("/api/split", json={"receipt": receipt, "sentence": sentence}).json()
        return {"label": name, "receipt": receipt, "instruction": s["instruction"], "payments": payments}

    lau = saved("lau", "Phước, Khôi, Nam chia đều", [{"person": "Phước", "amount": 567_000}])
    r = client.post("/api/ledger", json={"bills": [lau]}).json()
    assert r["ok"] and r["bills"][0]["shares"] == {"Phước": 189_000, "Khôi": 189_000, "Nam": 189_000}
    assert r["settle_up"] == [{"sender": "Khôi", "receiver": "Phước", "amount": 189_000},
                              {"sender": "Nam", "receiver": "Phước", "amount": 189_000}]

    pho = saved("pho", "Phuoc, Khôi chia đều", [])
    r = client.post("/api/ledger", json={"bills": [lau, pho], "merges": {"Phuoc": "Phước"}}).json()
    assert not r["ok"] and r["bills"][1]["gap"] == pho["receipt"]["total"]
    assert r["people"] == ["Phước", "Khôi", "Nam"] and r["settle_up"] is None

    pho["instruction"]["assignments"] = [{"item": 99, "people": ["Khôi"]}]
    assert client.post("/api/ledger", json={"bills": [pho]}).status_code == 422
    assert client.post("/api/ledger", json={"merges": {"A": "B", "B": "A"}}).status_code == 422
    assert client.post("/api/ledger", json={}).json()["settle_up"] == []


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
    assert seen and seen[0].suffix == ".jpg" and not seen[0].exists()  # the content decides, not the name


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


# Phuoc's sentence from the phone test (16 Dec), his own words; the items are made up.
PHUOC_6 = ("6 người: Phước, Anh, Lộc, Oanh, Huy, Nguyên. Phước bao luôn phần của Anh, Lộc bao luôn phần của Oanh. "
           "Tiger chia đều cho Phước, Lộc, Huy, Nguyên. Coca chia đều cho Anh và Oanh. redbull là phần của Nguyên. "
           "Còn lại chia đều.")
SIX = ["Phước", "Anh", "Lộc", "Oanh", "Huy", "Nguyên"]
BAR = ["Bia Tiger lon", "Coca Cola", "Redbull", "Lẩu thái", "Mực nướng"]


def test_a_group_after_a_line_name_is_about_that_line():
    # what FT-2 gave: people, treats and the rest right, no line assigned
    ft2 = SplitInstruction(people=SIX, treats=[{"payer": "Phước", "covers": ["Anh"]}, {"payer": "Lộc", "covers": ["Oanh"]}])
    r = check_names(PHUOC_6, ft2, BAR)
    assert (r.shared, r.shared_rest) == ([], False)  # no offer to give the rest to the Tiger group
    assert [(g.item, g.name, g.said, g.people) for g in r.items] == [
        (0, "Bia Tiger lon", "Tiger", ["Phước", "Lộc", "Huy", "Nguyên"]), (1, "Coca Cola", "Coca", ["Anh", "Oanh"])]
    right = ft2.model_copy(update={"assignments": [Assignment(item=0, people=["Phước", "Lộc", "Huy", "Nguyên"])]})
    assert [g.item for g in check_names(PHUOC_6, right, BAR).items] == [1]  # Tiger is right: nothing to ask


@pytest.mark.parametrize("sentence, items, groups, shared", [
    # two lines match "tiger": no line is pointed at, and the list is still not the rest
    ("Tiger chia đều cho Phước, Khôi", ["Bia Tiger", "Tiger Crystal"], [], []),
    # no line matches the words before: as before
    ("Hôm nay chia đều cho Phước, Khôi", ["Bia Tiger"], [], ["Phước", "Khôi"]),
    # a person's name before the list is not a line
    ("Nam bia, Phước chia đều cho Phước, Khôi", ["Bia Tiger", "Phước"], [], ["Phước", "Khôi"]),
    ("món bia tiger lon thì chia đều Phước, Khôi", ["Tiger"], [(0, ["Phước", "Khôi"])], []),
    ("phở bò chia đều cho Phước, Khôi", ["Phở gà", "Phở bò tái"], [(1, ["Phước", "Khôi"])], []),
])
def test_line_named_before_a_list(sentence, items, groups, shared):
    r = check_names(sentence, SplitInstruction(people=["Phước", "Khôi", "Nam"]), items)
    assert [(g.item, g.people) for g in r.items] == groups and r.shared == shared


def test_line_group_reaches_the_page(client):
    receipt = DEMO_RECEIPTS["lau"][1].model_dump()
    req = {"receipt": receipt, "sentence": "Lẩu thái chia đều Phước, Khôi, Nam, còn Linh uống bia tiger"}
    names = client.post("/api/split", json=req).json()["names"]
    # the keyword rules give the Lẩu line to everyone, Linh included
    assert names["items"] == [{"item": 0, "name": "Lẩu Thái hải sản", "said": "Lẩu thái", "people": ["Phước", "Khôi", "Nam"]}]
