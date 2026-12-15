"""Real, model-free engines behind the app interfaces (thin adapters; the logic lives in S1/S3 code).

- ``rules_parser``: S3's keyword rules ``aitra.parser.rules_v3.parse_split`` (the frozen v2 rules plus
  names of several words, "Huy Sơn" = one person), with errors turned into ``ParseError`` messages
  in Vietnamese. Known limit of v3: names next to each other without a comma or "và"
  ("Phước Nam chia đều") are read as one person.
- ``ocr_regex_reader``: S1's OCR+regex baseline (``aitra.reader.ocr_regex``: EasyOCR on CPU, then
  the frozen rules). It calls S1's public functions in order; no rule is copied here.

The wording of the messages is UI text, not training data.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from aitra.app.interfaces import ParseError, ReadError
from aitra.schema import LineItem, Receipt, SplitInstruction

NO_PERSON_VI = "Không tìm thấy tên ai trong câu. Hãy viết hoa tên, ví dụ: “Phước, Khôi, Nam chia đều”."
NOT_UNDERSTOOD_VI = "Không hiểu câu chia tiền. Hãy viết rõ ai ăn món nào, ví dụ: “Phước phở bò, Khôi cơm tấm, nước chia đều”."
OCR_FAILED_VI = "Không đọc được hóa đơn từ ảnh này. Hãy chụp lại thẳng, đủ sáng, cả tờ hóa đơn; hoặc dùng “+ Thêm dòng” để nhập tay."


def rules_parser(sentence: str, items: Sequence[LineItem]) -> SplitInstruction:
    from aitra.parser import rules_v3

    try:
        return rules_v3.parse_split(sentence, list(items))
    except rules_v3.ParseError as e:
        raise ParseError(NO_PERSON_VI if "no person" in str(e) else NOT_UNDERSTOOD_VI) from e
    except (ValidationError, ValueError) as e:
        raise ParseError(NOT_UNDERSTOOD_VI) from e


def ocr_regex_reader(image_path: Path) -> Receipt:
    from aitra.reader import ocr_regex
    from aitra.reader.data import open_image

    # S1's OCR hides the GPUs (CUDA_VISIBLE_DEVICES=-1) to stay on CPU. In the app the same process
    # may load a GPU model later, so put the variable back once OCR has run.
    before = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        boxes = ocr_regex.ocr_boxes(open_image(Path(image_path)), gpu=False)
    finally:
        if before is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = before
    try:
        receipt = ocr_regex.to_receipt(ocr_regex.parse_lines(ocr_regex.group_lines(boxes)))
    except (ValueError, TypeError, KeyError, IndexError) as e:
        raise ReadError(OCR_FAILED_VI) from e
    if receipt is None:
        raise ReadError(OCR_FAILED_VI)
    return receipt
