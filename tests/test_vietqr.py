"""VietQR payloads and the QR codes drawn for them. CPU only; nothing leaves the machine."""

import pytest
from fastapi.testclient import TestClient

from aitra.app.main import create_app
from aitra.qr import QrError, encode, svg
from aitra.vietqr import BANKS, VietQrError, crc16, crc_ok, fields, note_text, payload

# Published examples, copied as printed:
# - pub.dev vietqr_gen docs (Techcombank 970407, account 9602091996, no amount)
# - emvqrhub.com, TLV format page (synthetic: Vietcombank 970436, account 0011001234567, with MCC and merchant name)
PUBLISHED = [
    "00020101021138540010A00000072701240006970407011096020919960208QRIBFTTA53037045802VN630434A0",
    "00020101021138570010A00000072701270006970436011300110012345670208QRIBFTTA5204581253037045802VN"
    "5908Demo Pho6006Ha Noi6304E36C",
]


def test_crc_standard_check_value():
    assert crc16("123456789") == "29B1"  # CRC-16/CCITT-FALSE check value


@pytest.mark.parametrize("text", PUBLISHED)
def test_crc_of_published_examples(text):
    assert crc_ok(text)
    assert not crc_ok(text[:-1] + ("0" if text[-1] != "0" else "1"))


def test_static_payload_is_the_published_one():
    assert payload("970407", "9602091996") == PUBLISHED[0]


def test_payload_with_amount_and_note():
    p = payload("970436", "0011 0012 34567", 39_000, "Khôi trả Phước · 7-Eleven")
    top = fields(p)
    assert crc_ok(p) and list(top) == ["00", "01", "38", "53", "54", "58", "62", "63"]
    assert (top["00"], top["01"], top["53"], top["54"], top["58"]) == ("01", "12", "704", "39000", "VN")
    acct = fields(top["38"])
    assert (acct["00"], acct["02"]) == ("A000000727", "QRIBFTTA")
    assert fields(acct["01"]) == {"00": "970436", "01": "0011001234567"}
    assert fields(top["62"]) == {"08": "Khoi tra Phuoc 7 Eleven"}


def test_note_text():
    assert note_text("  Đặng Hữu Phước,   lẩu!! ") == "Dang Huu Phuoc lau"
    assert len(note_text("x" * 40)) == 25 and note_text("…") == ""
    assert note_text("Khôi trả Phước Lẩu Thái (mẫu)") == "Khoi tra Phuoc Lau Thai"  # whole words


@pytest.mark.parametrize("args", [("97043", "1"), ("970436", ""), ("970436", "1" * 20), ("970436", "12/34"),
                                  ("970436", "1", 0), ("970436", "1", -5)])
def test_bad_input_is_refused(args):
    with pytest.raises(VietQrError):
        payload(*args)


def test_banks_list():
    bins = [b for b, _ in BANKS]
    assert len(set(bins)) == len(bins) and all(len(b) == 6 and b.isdigit() for b in bins)
    assert dict(BANKS)["970436"] == "Vietcombank"


cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


def decode(modules, scale=6):
    """OpenCV's default detector misses about 4% of these clean images from version 5 up (it does
    not find the code); its Aruco-based detector reads those, so the content is right. Try both."""
    img = np.where(np.pad(np.array(modules, dtype=np.uint8), 4) == 1, 0, 255).astype(np.uint8)
    img = np.kron(img, np.ones((scale, scale), dtype=np.uint8))
    return cv2.QRCodeDetector().detectAndDecode(img)[0] or cv2.QRCodeDetectorAruco().detectAndDecode(img)[0]


@pytest.mark.parametrize("n", [1, 14, 15, 40, 90, 130, 160, 213])
def test_qr_codes_decode(n):
    text = ("00020101021238570010A0000007270127" * 8)[:n]
    assert decode(encode(text)) == text


def test_vietqr_code_decodes_to_the_payload():
    p = payload("970436", "0011001234567", 1_234_000, "Nguyen Van A tra lau thai")
    assert decode(encode(p)) == p
    s = svg(p)
    assert s.startswith("<svg") and 'viewBox="0 0 ' in s


def test_random_vietqr_codes_decode():
    import random
    rng = random.Random(1216)
    for _ in range(100):
        words = " ".join(rng.choice(["Khôi", "trả", "Phước", "lẩu", "bia", "7-Eleven"]) for _ in range(rng.randint(0, 6)))
        p = payload(rng.choice(BANKS)[0], str(rng.randrange(10**5, 10**19)), rng.randrange(1, 10**6) * 1000, words)
        assert decode(encode(p)) == p


def test_too_long_for_the_encoder():
    with pytest.raises(QrError):
        encode("x" * 214)


def test_endpoint():
    client = TestClient(create_app())
    banks = client.get("/api/banks").json()
    assert banks[0] == {"bin": "970436", "name": "Vietcombank"}
    r = client.post("/api/vietqr", json={"bin": "970436", "account": "0011001234567", "amount": 39_000, "note": "Khôi trả Phước"})
    body = r.json()
    assert r.status_code == 200 and crc_ok(body["payload"]) and body["svg"].startswith("<svg")
    assert r.headers["cache-control"] == "no-store"
    bad = client.post("/api/vietqr", json={"bin": "97", "account": "1", "amount": 1000})
    assert bad.status_code == 422 and "BIN" in bad.json()["detail"]
