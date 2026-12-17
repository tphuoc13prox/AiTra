"""Repair of reader outputs the strict parse refused (app only). Made-up receipts, no model, CPU only."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aitra.app import pipeline
from aitra.app.interfaces import Engines
from aitra.app.main import create_app
from aitra.app.models import Engine
from aitra.app.repair import NOTES, repair_receipt
from aitra.reader.infer import ReaderError
from aitra.reader.prompt import extract_receipt
from aitra.schema import LineItem, Receipt


def raw(items: str, total: str = "100000", extra: str = "") -> str:
    """A reader output with the given item objects, as the model writes it (text around the JSON)."""
    return f'Here is the receipt:\n{{"merchant":"Quán Thử","items":[{items}],{extra}"total":{total}}}\n'


def item(line: LineItem | dict) -> tuple:
    d = line.model_dump() if isinstance(line, LineItem) else line
    return d["name"], d["quantity"], d["unit_price"], d["amount"]


def test_leading_zero_quantity_is_the_reading_that_matches_the_amount():
    out = raw('{"name":"Rau muống","quantity":0400,"unit_price":30000,"amount":12000},'
              '{"name":"Bia","quantity":02,"unit_price":20000,"amount":40000}', total="52000")
    assert extract_receipt(out) is None  # not JSON: the strict parse refuses it
    receipt, notes = repair_receipt(out)
    assert [item(i) for i in receipt.items] == [("Rau muống", 0.4, 30000, 12000), ("Bia", 2.0, 20000, 40000)]
    assert receipt.total == 52000 and notes == [NOTES["numbers"]]


def test_leading_zero_with_no_matching_reading_is_a_plain_integer():
    receipt, _ = repair_receipt(raw('{"name":"Khăn lạnh","quantity":0400,"unit_price":1000,"amount":5000}', total="05000"))
    assert item(receipt.items[0]) == ("Khăn lạnh", 400, 1000, 5000) and receipt.total == 5000


def test_weighed_quantity_in_the_unit_price_column_is_swapped_back():
    receipt, notes = repair_receipt(raw('{"name":"Thịt ba chỉ","quantity":45900,"unit_price":0632,"amount":29009}'))
    assert item(receipt.items[0]) == ("Thịt ba chỉ", 0.632, 45900, 29009)
    assert notes == [NOTES["numbers"], NOTES["swapped"]]


@pytest.mark.parametrize("q, u, a, expected", [
    (12000, 2, 24000, (2, 12000, 24000)),  # price in the quantity column: swapped
    (2, 12000, 24000, (2, 12000, 24000)),  # already right
    (3, 500, 1500, (3, 500, 1500)),  # both small: left alone
    (12000, 2, 30000, (12000, 2, 30000)),  # does not add up: left for the check to flag
])
def test_swapped_columns(q, u, a, expected):
    out = raw(f'{{"name":"Bánh","quantity":{q},"unit_price":{u},"amount":{a}}},'
              '{"name":"Trà","quantity":1,"unit_price":05000,"amount":5000}')  # one slip makes the repair run
    receipt, notes = repair_receipt(out)
    assert item(receipt.items[0])[1:] == expected and item(receipt.items[1])[1:] == (1, 5000, 5000)
    assert (NOTES["swapped"] in notes) == (expected[0] != q)


@pytest.mark.parametrize("name, expected", [
    ("123456 Sữa tươi", "Sữa tươi"),
    ("12345 Cà chua", "Cà chua"),
    ("1234567 Dưa hấu", "Dưa hấu"),
    ("1234 Táo", "1234 Táo"),  # 4 digits: not an item code
    ("12345678 Lê", "12345678 Lê"),  # 8 digits: not an item code (a barcode is longer, a size shorter)
    ("123456", "123456"),  # nothing after it: kept, the name must not become empty
    ("Bia 333", "Bia 333"),
])
def test_item_codes_are_dropped_from_names(name, expected):
    out = raw(json.dumps({"name": name, "quantity": 1, "unit_price": 10000, "amount": 10000}), total="010000")
    receipt, notes = repair_receipt(out)
    assert receipt.items[0].name == expected and (NOTES["codes"] in notes) == (expected != name)


def test_nothing_is_invented():
    out = raw('{"name":"Nước suối","quantity":1,"unit_price":0,"amount":0},'
              '{"name":"Rau 0400 g","quantity":0400,"unit_price":30000,"amount":12000}',
              total="012000", extra='"subtotal":null,"discount":0,"vat":0.0,')
    receipt, _ = repair_receipt(out)
    assert item(receipt.items[0]) == ("Nước suối", 1, 0, 0)  # amount 0 stays for the user to fix
    assert receipt.items[1].name == "Rau 0400 g"  # numbers inside strings are text
    assert receipt.subtotal is None and receipt.discount == 0 and receipt.total == 12000


@pytest.mark.parametrize("out", [
    "no JSON here at all",
    raw('{"name":"Bia","quantity":02,"unit_price":20000}'),  # no amount
    raw('{"name":"Bia","quantity":0,"unit_price":20000,"amount":40000}', total="040000"),  # quantity 0
    '{"items":[{"name":"Bia","quantity":02,"unit_price":20000,"amount":40000}],"total":',  # cut off
])
def test_unrepairable_output_stays_refused(out):
    assert repair_receipt(out) is None


# ---------------------------------------------------------------- in the app

def vlm_writing(text: str):
    def reader(path: Path) -> Receipt:
        raise ReaderError(text)
    return reader


def ocr(path: Path) -> Receipt:
    return Receipt(items=[LineItem(name="OCR DONG", quantity=1, amount=12000)], total=12000)


def engines(text: str) -> Engines:
    return Engines([Engine("vlm", fn=vlm_writing(text)), Engine("ocr", fn=ocr)],
                   [Engine("rules", spec="aitra.app.engines:rules_parser")])


SLIP = raw('{"name":"123456 Rau muống","quantity":0400,"unit_price":30000,"amount":12000}', total="12000")


def test_repaired_read_is_the_readers_answer_not_a_fallback(tmp_path):
    out = pipeline.read(engines(SLIP), tmp_path / "a.jpg")
    assert out.engine == "vlm" and len(out.attempts) == 1
    a = out.attempts[0]
    assert a.ok and a.repaired and a.error is None and "số có chữ số 0 ở đầu" in a.note and "bỏ mã hàng" in a.note
    assert item(out.receipt.items[0]) == ("Rau muống", 0.4, 30000, 12000)


def test_unrepairable_read_still_falls_back(tmp_path):
    out = pipeline.read(engines('{"items":[{"name":"Bia","quantity":02'), tmp_path / "a.jpg")
    assert out.engine == "ocr" and [(a.engine, a.ok, a.repaired) for a in out.attempts] == [("vlm", False, False), ("ocr", True, False)]
    assert out.attempts[0].error.startswith("ReaderError")


def test_repaired_flag_reaches_the_page():
    client = TestClient(create_app(engines(SLIP)))
    body = client.post("/api/read", files={"image": ("a.jpg", b"\xff\xd8\xff fake", "image/jpeg")}).json()
    assert body["engine"] == "vlm" and body["attempts"][0]["repaired"] is True and body["attempts"][0]["ok"] is True
    assert body["check"]["ok"] and body["receipt"]["items"][0]["name"] == "Rau muống"
