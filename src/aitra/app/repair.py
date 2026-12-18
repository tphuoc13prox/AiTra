"""Second chance for a reader output the strict parse refused (app only; the eval keeps the strict parse).

Phone test, 17 Dec, a long supermarket receipt: the reader wrote weighed quantities as JSON numbers
with a leading zero (``"unit_price":0400`` for 0,400 kg), which is not JSON, so the whole read went
to the OCR fallback and its poor item names. On the same receipt the quantity and unit price columns
were swapped and the names began with the shop's item code. Repairs, in order:

1. Numbers with leading zeros are read both ways (``0400`` = 0.4 or 400) and the reading kept is the
   one for which quantity x unit price matches the amount; with no match, the plain integer.
2. Quantity and unit price are swapped when they look swapped: the product matches the amount but
   the "quantity" is price-like (>= 1000) and the "unit price" is not (< 1000), or only the swapped
   reading fits the schema (a fractional unit price).
3. A leading 5-7 digit item code and its space are dropped from item names.

Phone test, 18 Dec, a food-delivery slip: 0 d option lines under a dish ("[+0đ]" choices, a free
gift) came out as items with quantity 0 and no amount, and two names ended in Arabic letters.

4. Option lines: an item with no amount, quantity 0 or none, and no unit price is dropped (nothing
   to pay, nothing to invent). If no item is left, the repair fails and the next engine reads.
5. Printed 0 d lines: an item with amount 0 and quantity 0 or none keeps its 0 and gets quantity 1,
   so it stays on the bill where the user sees it and can delete it.
6. Letters of other scripts (Arabic, CJK, Cyrillic, ...) and invisible format marks are removed from
   item names; Vietnamese letters and marks, ASCII digits, punctuation and symbols such as ₫ stay,
   and the spaces left behind are collapsed. A name that would become empty is kept as it was.

Nothing else is changed: no amount is computed or invented (an amount of 0 stays for the user to
fix), and the result goes through the same Receipt validation and the usual check and review.
"""

from __future__ import annotations

import itertools
import json
import re
import unicodedata
from typing import Any

from pydantic import ValidationError

from aitra.reader.prompt import _balanced_objects  # read-only use of S1's scanner
from aitra.schema import Receipt

_LZ = "\u0001lz:"  # marks a number with leading zeros, kept as a string until the line is known
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_LEADING_ZERO = re.compile(r"-?0\d")
_ITEM_CODE = re.compile(r"^\s*\d{5,7}\s+(?=\S)")
PRICE_LIKE = 1000  # VND: unit prices are at least this, quantities below it

NOTES = {
    "numbers": "số có chữ số 0 ở đầu",
    "swapped": "đổi chỗ số lượng và đơn giá",
    "codes": "bỏ mã hàng ở đầu tên",
    "options": "bỏ dòng tùy chọn 0đ",
    "zero_lines": "dòng 0đ để số lượng 1",
    "script": "bỏ ký tự lạ trong tên",
}
# First word of the Unicode name of punctuation and symbols that belong to another script.
_OTHER_SCRIPTS = {"ARABIC", "HEBREW", "CJK", "IDEOGRAPHIC", "HIRAGANA", "KATAKANA", "HANGUL", "THAI", "LAO",
                  "KHMER", "CYRILLIC", "GREEK", "DEVANAGARI", "BENGALI", "TAMIL", "SYRIAC", "ARMENIAN", "GEORGIAN"}


def _keep_char(c: str) -> bool:
    if c.isascii():
        return True
    cat, name = unicodedata.category(c), unicodedata.name(c, "")
    if cat.startswith("L"):
        return name.startswith("LATIN")
    if cat.startswith("M"):
        return name.startswith("COMBINING")  # Vietnamese marks when the text is decomposed
    if cat.startswith("N"):
        return False  # digits of other scripts (ASCII digits are kept above)
    if cat in ("Cf", "Co", "Cn", "Cs"):
        return False  # invisible direction marks, private use, unassigned
    return name.split(" ", 1)[0] not in _OTHER_SCRIPTS


def _latin_name(name: str) -> str:
    kept = " ".join("".join(c if _keep_char(c) else " " for c in name).split())
    return kept or name


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0)


def _option_line(item: Any) -> bool:
    """A 0 d choice under a dish written as an item: no amount, no quantity, no unit price."""
    return (isinstance(item, dict) and item.get("amount") is None
            and _missing(item.get("quantity")) and item.get("unit_price") in (None, 0))


def _mark_leading_zeros(text: str) -> tuple[str, bool]:
    """Turn number tokens like 0400 (outside strings) into marked strings; say if there was any."""
    out, i, n, in_str, esc, found = [], 0, len(text), False, False, False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "-" or ch.isdigit():
            m = _NUMBER.match(text, i)
            if m:
                tok = m.group()
                if _LEADING_ZERO.match(tok):
                    out.append(json.dumps(_LZ + tok))
                    found = True
                else:
                    out.append(tok)
                i = m.end()
                continue
        out.append(ch)
        i += 1
    return "".join(out), found


def _readings(value: Any) -> list[float]:
    """Possible values of a field: one for a normal number, two for a marked one (int first)."""
    if isinstance(value, str) and value.startswith(_LZ):
        tok = value[len(_LZ):]
        sign = -1 if tok.startswith("-") else 1
        digits = tok.lstrip("-")
        if "." in digits or "e" in digits.lower():
            return [float(tok)]
        return [sign * int(digits), sign * float("0." + digits[1:])]
    return [value]


def _whole(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and float(x).is_integer()


def _matches(q: float, u: float, amount: float) -> bool:
    return abs(q * u - amount) <= max(1.0, 0.01 * amount)


def _fix_item(item: dict[str, Any], notes: set[str]) -> None:
    name = item.get("name")
    if isinstance(name, str) and (latin := _latin_name(name)) != name:
        item["name"] = name = latin
        notes.add("script")
    if isinstance(name, str) and _ITEM_CODE.match(name):
        item["name"] = _ITEM_CODE.sub("", name, count=1)
        notes.add("codes")
    if item.get("amount") == 0 and _missing(item.get("quantity")):
        item["quantity"] = 1  # a printed 0 d line: kept, for the user to see and delete
        notes.add("zero_lines")

    marked = any(isinstance(item.get(k), str) and item[k].startswith(_LZ) for k in ("quantity", "unit_price", "amount"))
    if marked:
        notes.add("numbers")
    q_all, u_all, a_all = (_readings(item.get(k)) for k in ("quantity", "unit_price", "amount"))
    a_all = [a for a in a_all if _whole(a)] or a_all[:1]
    numeric = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (*q_all, *u_all, *a_all))
    chosen = None
    if numeric:
        # unswapped before swapped, integer readings before decimal ones
        for swap in (False, True):
            for q, u, a in itertools.product(q_all, u_all, a_all):
                if swap:
                    q, u = u, q
                if q > 0 and _whole(u) and u >= 0 and _matches(q, u, a):
                    chosen = (q, u, a, swap)
                    break
            if chosen:
                break
    if chosen:
        q, u, a, swap = chosen
        if not swap and q >= PRICE_LIKE and u < PRICE_LIKE and _whole(q) and q > u:
            q, u, swap = u, q, True  # the product fits, but the columns are the wrong way round
    else:
        q, u, a, swap = q_all[0], u_all[0], a_all[0], False
    if swap:
        notes.add("swapped")
    if "quantity" in item or swap:
        item["quantity"] = int(q) if _whole(q) else q
    if "unit_price" in item or swap:
        item["unit_price"] = int(u) if _whole(u) else u
    if "amount" in item:
        item["amount"] = int(a) if _whole(a) else a


def _plain_numbers(value: Any) -> Any:
    """Marked numbers outside the item lines (total, VAT, ...) are plain integers."""
    if isinstance(value, dict):
        return {k: _plain_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain_numbers(v) for v in value]
    if isinstance(value, str) and value.startswith(_LZ):
        return _readings(value)[0]
    return value


def repair_receipt(raw: str) -> tuple[Receipt, list[str]] | None:
    """(Receipt, what was repaired, in words for the page) from an output the strict parse refused,
    or None when it still cannot be read."""
    text, _ = _mark_leading_zeros(raw)
    for blob in _balanced_objects(text):
        try:
            data = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            continue
        notes: set[str] = set()
        options = [it for it in data["items"] if _option_line(it)]
        if options:
            data["items"] = [it for it in data["items"] if not _option_line(it)]
            notes.add("options")
        for item in data["items"]:
            if isinstance(item, dict):
                _fix_item(item, notes)
        if any(isinstance(v, str) and v.startswith(_LZ) for v in data.values()):
            notes.add("numbers")
        data = _plain_numbers(data)
        try:
            receipt = Receipt.model_validate(data)
        except (ValidationError, ValueError, TypeError):
            continue
        return receipt, [NOTES[k] for k in NOTES if k in notes]
    return None
