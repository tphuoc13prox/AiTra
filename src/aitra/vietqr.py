"""VietQR payloads (NAPAS 247 transfer to an account), built here, with no outside service.

EMVCo merchant-presented QR, as NAPAS uses it for VietQR:

- 00 "01" payload format; 01 "11" static or "12" with an amount (one payment)
- 38 merchant account: 00 GUID "A000000727"; 01 beneficiary (00 bank BIN, 01 account number);
  02 service "QRIBFTTA" (transfer to an account)
- 53 "704" (VND); 54 amount, whole đồng; 58 "VN"; 62 additional data: 08 purpose (the transfer note)
- 63 CRC-16/CCITT-FALSE (polynomial 0x1021, start 0xFFFF) over everything before it, "6304" included,
  as 4 uppercase hex digits

Each field is ID (2 digits) + length (2 digits) + value. The transfer note is written without
diacritics, letters, digits and spaces only, at most 25 characters, since bank apps differ in what they accept.
"""

from __future__ import annotations

import re
import unicodedata

GUID = "A000000727"
SERVICE_ACCOUNT = "QRIBFTTA"
NOTE_MAX = 25

# (BIN, name shown) for common banks. Source: https://api.vietqr.io/v2/banks ("bin", "shortName"),
# read on 16 Dec 2026, 78 banks in all; any other 6-digit BIN can be typed in by hand.
BANKS: tuple[tuple[str, str], ...] = (
    ("970436", "Vietcombank"), ("970415", "VietinBank"), ("970418", "BIDV"), ("970405", "Agribank"),
    ("970407", "Techcombank"), ("970422", "MBBank"), ("970416", "ACB"), ("970432", "VPBank"),
    ("970423", "TPBank"), ("970403", "Sacombank"), ("970441", "VIB"), ("970443", "SHB"),
    ("970437", "HDBank"), ("970426", "MSB"), ("970448", "OCB"), ("970440", "SeABank"),
    ("970431", "Eximbank"), ("970449", "LPBank"), ("970428", "NamABank"), ("970438", "BaoVietBank"),
    ("546034", "CAKE"), ("963388", "Timo"),
)


class VietQrError(ValueError):
    """Message is shown to the user as is."""


def crc16(data: str) -> str:
    crc = 0xFFFF
    for b in data.encode("ascii"):
        crc ^= b << 8
        for _ in range(8):
            crc = (crc << 1) ^ 0x1021 if crc & 0x8000 else crc << 1
            crc &= 0xFFFF
    return f"{crc:04X}"


def tlv(tag: str, value: str) -> str:
    if len(value) > 99:
        raise VietQrError(f"trường {tag} quá dài")
    return f"{tag}{len(value):02d}{value}"


def note_text(text: str) -> str:
    """Vietnamese text as a transfer note: no diacritics, letters, digits and spaces, <= 25 characters."""
    s = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^A-Za-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > NOTE_MAX:  # end on a whole word when there is one
        cut = s[:NOTE_MAX + 1].rsplit(" ", 1)[0]
        s = cut if " " in s[:NOTE_MAX + 1] else s[:NOTE_MAX]
    return s.strip()


def payload(bank_bin: str, account: str, amount: int | None = None, note: str = "") -> str:
    """The text to put in the QR code."""
    if not re.fullmatch(r"\d{6}", bank_bin or ""):
        raise VietQrError("mã ngân hàng (BIN) phải có 6 chữ số")
    account = re.sub(r"[\s.-]", "", account or "")
    if not re.fullmatch(r"[0-9A-Za-z]{1,19}", account):
        raise VietQrError("số tài khoản chỉ gồm chữ số (hoặc chữ), tối đa 19 ký tự")
    if amount is not None and not 0 < amount < 10**13:
        raise VietQrError("số tiền phải lớn hơn 0")
    beneficiary = tlv("00", bank_bin) + tlv("01", account)
    out = (tlv("00", "01") + tlv("01", "11" if amount is None else "12")
           + tlv("38", tlv("00", GUID) + tlv("01", beneficiary) + tlv("02", SERVICE_ACCOUNT))
           + tlv("53", "704") + ("" if amount is None else tlv("54", str(int(amount)))) + tlv("58", "VN"))
    note = note_text(note)
    if note:
        out += tlv("62", tlv("08", note))
    out += "6304"
    return out + crc16(out)


def fields(text: str) -> dict[str, str]:
    """ID -> value of one level of fields; raises when the lengths do not add up."""
    out, i = {}, 0
    while i < len(text):
        tag, n = text[i:i + 2], text[i + 2:i + 4]
        if len(tag) < 2 or not n.isdigit() or i + 4 + int(n) > len(text):
            raise VietQrError("chuỗi VietQR hỏng")
        out[tag] = text[i + 4:i + 4 + int(n)]
        i += 4 + int(n)
    return out


def crc_ok(text: str) -> bool:
    return len(text) > 8 and text[-8:-4] == "6304" and crc16(text[:-4]) == text[-4:].upper()
