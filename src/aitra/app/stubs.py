"""Stand-ins for the receipt reader (S1) and split parser (S3) until the models are wired in.

The stub reader ignores the photo and returns a fixed demo bill with one misread line, so the
fix-a-line flow can be tried. The stub parser only finds names (capitalised words) and
"X bao" (X treats everyone); every line is shared equally. Neither is a baseline to evaluate.
"""

from __future__ import annotations

import re
from pathlib import Path

from aitra.app.interfaces import ParseError
from aitra.schema import LineItem, Receipt, SplitInstruction, Treat

DEMO_RECEIPTS: dict[str, tuple[str, Receipt]] = {
    "lau": (
        "Lẩu Thái (khớp)",
        Receipt(
            merchant="Lẩu Thái (mẫu)",
            items=[
                LineItem(name="Lẩu Thái hải sản", amount=350_000),
                LineItem(name="Bia Tiger", quantity=6, unit_price=25_000, amount=150_000),
                LineItem(name="Nước ngọt", quantity=2, unit_price=15_000, amount=30_000),
            ],
            subtotal=530_000,
            discount=30_000,
            service_fee=25_000,
            vat=42_000,
            total=567_000,
        ),
    ),
    "lau-doc-sai": (
        "Lẩu Thái (đọc sai một dòng)",
        Receipt(
            merchant="Lẩu Thái (mẫu)",
            items=[
                LineItem(name="Lẩu Thái hải sản", amount=350_000),
                LineItem(name="Bia Tiger", quantity=6, unit_price=25_000, amount=180_000),
                LineItem(name="Nước ngọt", quantity=2, unit_price=15_000, amount=30_000),
            ],
            subtotal=530_000,
            discount=30_000,
            service_fee=25_000,
            vat=42_000,
            total=567_000,
        ),
    ),
    "pho": (
        "Quán phở (VAT đã gồm)",
        Receipt(
            merchant="Quán phở (mẫu)",
            items=[
                LineItem(name="Phở bò tái", amount=65_000),
                LineItem(name="Phở gà", amount=60_000),
                LineItem(name="Bún chả", amount=55_000),
                LineItem(name="Trà đá", quantity=3, unit_price=5_000, amount=15_000),
            ],
            vat=14_444,
            vat_included=True,
            total=195_000,
        ),
    ),
}

STUB_READER_DEMO = "lau-doc-sai"


def read_receipt(image_path: Path) -> Receipt:
    """Stub: ignores the image."""
    return DEMO_RECEIPTS[STUB_READER_DEMO][1].model_copy(deep=True)


# Capitalised words that start Vietnamese bill sentences but are not names.
_NOT_NAMES = {
    "Ai", "Anh", "Bao", "Bia", "Bill", "Chia", "Chị", "Cả", "Còn", "Em", "Hết", "Hoá", "Hóa",
    "Lẩu", "Mình", "Mỗi", "Món", "Nước", "Phở", "Riêng", "Trà", "Tất", "Tôi", "Tổng", "Tui",
}
_WORD = r"[^\W\d_]+"


def parse_split(sentence: str, items: list[LineItem]) -> SplitInstruction:
    """Stub: people = capitalised words; "X bao" = X pays for everyone; equal split."""
    words = re.findall(_WORD, sentence)
    people = list(dict.fromkeys(w for w in words if w[0].isupper() and w not in _NOT_NAMES))
    if not people:
        raise ParseError("Không tìm thấy tên ai trong câu. Hãy viết hoa tên, ví dụ: “Phước, Khôi, Nam chia đều”.")
    treats = [
        Treat(payer=m.group(1))
        for m in re.finditer(rf"({_WORD})\s+bao\b", sentence)
        if m.group(1) in people
    ]
    return SplitInstruction(people=people, treats=treats[:1])
