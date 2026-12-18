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


# ---------------------------------------------------------------- 18 Dec: a food-delivery slip

DISH = '{"name":"Cơm gà xối mỡ","quantity":1,"unit_price":null,"amount":65000}'
DRINK = '{"name":"Trà đào","quantity":1,"unit_price":null,"amount":25000}'


def test_option_lines_without_an_amount_are_dropped():
    out = raw(DISH + ',{"name":"Ít cơm [+0đ]","quantity":0},{"name":"Thêm nước mắm","quantity":0,"unit_price":null},'
              '{"name":"Không hành"},' + DRINK, total="90000")
    assert extract_receipt(out) is None  # quantity 0 and no amount: refused by the strict parse
    receipt, notes = repair_receipt(out)
    assert [item(i) for i in receipt.items] == [("Cơm gà xối mỡ", 1, None, 65000), ("Trà đào", 1, None, 25000)]
    assert notes == [NOTES["options"]] and receipt.total == 90000


@pytest.mark.parametrize("line", [
    '{"name":"Topping","quantity":2}',  # a quantity: not an option line, nothing to invent
    '{"name":"Topping","quantity":0,"unit_price":5000}',  # a price: not an option line either
])
def test_lines_with_a_quantity_or_price_but_no_amount_are_not_dropped(line):
    assert repair_receipt(raw(DISH + "," + line, total="65000")) is None


def test_printed_zero_lines_get_quantity_one():
    out = raw(DISH + ',{"name":"Quà tặng: khăn ướt","quantity":0,"amount":0},'
              '{"name":"Ống hút","amount":0},' + DRINK, total="90000")
    receipt, notes = repair_receipt(out)
    assert [item(i) for i in receipt.items][1:3] == [("Quà tặng: khăn ướt", 1, None, 0), ("Ống hút", 1, None, 0)]
    assert len(receipt.items) == 4 and notes == [NOTES["zero_lines"]]


@pytest.mark.parametrize("name, expected", [
    ("Cơm gà xối mỡ\u0645\u0646", "Cơm gà xối mỡ"),  # Arabic letters at the end of a word
    ("Bún \u0628\u0644 chả", "Bún chả"),  # in the middle: the space left behind is collapsed
    ("Trà sữa 珍珠 size L", "Trà sữa size L"),
    ("Phở\u200f bò", "Phở bò"),  # an invisible right-to-left mark
    ("Bánh \u0661\u0662 cái", "Bánh cái"),  # Arabic-Indic digits
    ("Phở bò tái, nạm (L) - 50% đá & ₫", "Phở bò tái, nạm (L) - 50% đá & ₫"),  # Vietnamese and punctuation stay
    ("Đậu hũ chiên – “giòn”", "Đậu hũ chiên – “giòn”"),
    ("Pho\u0302\u0301 bo\u0300", "Pho\u0302\u0301 bo\u0300"),  # decomposed Vietnamese marks stay
    ("\u0645\u0646", "\u0645\u0646"),  # nothing would be left: kept as it was
])
def test_letters_of_other_scripts_are_dropped_from_names(name, expected):
    out = raw(json.dumps({"name": name, "quantity": 1, "amount": 10000}, ensure_ascii=False) + ',{"name":"x","quantity":0}',
              total="10000")
    receipt, notes = repair_receipt(out)
    assert receipt.items[0].name == expected and (NOTES["script"] in notes) == (expected != name)


def test_the_delivery_slip_shape_is_read_with_all_three_repairs(tmp_path):
    out = raw('{"name":"Cơm gà\u0645","quantity":1,"unit_price":null,"amount":65000},{"name":"Ít cơm [+0đ]","quantity":0},'
              '{"name":"Quà tặng\u0628","quantity":0},{"name":"Thẻ cào","quantity":0,"amount":0},' + DRINK, total="90000")
    a = pipeline.read(engines(out), tmp_path / "a.jpg").attempts[0]
    assert a.ok and a.repaired and a.note == ("Đã sửa kết quả đọc: bỏ dòng tùy chọn 0đ, dòng 0đ để số lượng 1, "
                                              "bỏ ký tự lạ trong tên")


def test_a_repair_that_would_leave_no_items_still_falls_back(tmp_path):
    out = raw('{"name":"Ít cơm [+0đ]","quantity":0},{"name":"Quà tặng","quantity":0}', total="0")
    assert repair_receipt(out) is None
    got = pipeline.read(engines(out), tmp_path / "a.jpg")
    assert got.engine == "ocr" and [(a.engine, a.ok, a.repaired) for a in got.attempts] == [("vlm", False, False), ("ocr", True, False)]
