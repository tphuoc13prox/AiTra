"""CPU tests for the frozen OCR+regex rules (no OCR engine needed: rules run on text lines)."""

from aitra.reader.ocr_regex import group_lines, parse_lines, to_receipt


def _items(lines):
    r = to_receipt(parse_lines(lines))
    assert r is not None
    return [(i.name, i.quantity, i.amount) for i in r.items], r


def test_column_style_with_summary():
    items, r = _items(["Nhà hàng Môn", "PHIẾU THANH TOÁN", "Ngày: 08/12/26 20:34", "Tên món SL Đơn giá Thành tiền",
                       "Chả quế 2.5 59000 147500", "Giò heo rút xương 100000 200000", "hầm bát bửu",
                       "Trà tắc 39000 78000", "Subtotal 425.500đ", "Thuế GTGT 8% 34.040đ", "Total 459.540đ"])
    assert items == [("Chả quế", 2.5, 147500), ("Giò heo rút xương hầm bát bửu", 2.0, 200000), ("Trà tắc", 2.0, 78000)]
    assert (r.merchant, r.subtotal, r.vat, r.total) == ("Nhà hàng Môn", 425500, 34040, 459540)


def test_two_line_style_and_qty_markers():
    items, r = _items(["HÓA ĐƠN", "Item Amount", "SƯỜN ỐP LA", "X1 35,000", "GỎI BÒ ĐẠI HÀN", "x3 165,000",
                       "Phô mai que", "1 x 75.000 75.000", "Cộng tiền hàng 275,000đ", "Total 275,000đ"])
    assert items == [("SƯỜN ỐP LA", 1.0, 35000), ("GỎI BÒ ĐẠI HÀN", 3.0, 165000), ("Phô mai que", 1.0, 75000)]
    assert r.total == 275000


def test_ocr_number_damage_and_dates_ignored():
    items, _ = _items(["Quán A", "28/03/2025 14:08", "Bò lúc lắc 2 2o0.0oo", "Cơm chiên 430. ,000", "Tổng 630.000"])
    assert items == [("Bò lúc lắc", 2.0, 200000), ("Cơm chiên", 1.0, 430000)]


def test_no_items_is_invalid():
    assert to_receipt(parse_lines(["Cảm ơn quý khách"])) is None


def test_group_lines_by_vertical_overlap():
    boxes = [{"x0": 300, "y0": 10, "x1": 380, "y1": 30, "text": "35.000", "conf": 1},
             {"x0": 10, "y0": 12, "x1": 120, "y1": 32, "text": "Phở bò", "conf": 1},
             {"x0": 10, "y0": 50, "x1": 120, "y1": 70, "text": "Tổng", "conf": 1}]
    assert group_lines(boxes) == ["Phở bò 35.000", "Tổng"]


def test_amount_only_first_line_without_name_does_not_crash():
    # v1.1: a priced line with no letters, before any item and with no name line above, is skipped
    d = parse_lines(["45.000", "Cơm tấm 1 45.000", "Tổng cộng 45.000"])
    assert [i["name"] for i in d["items"]] == ["Cơm tấm"]
