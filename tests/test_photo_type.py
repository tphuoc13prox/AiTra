"""Photo types: the camera's JPEG passes; HEIC and other files are refused with a clear message.

Phone test, 16 Dec (Samsung S25, Edge): with only an "accept" list, the phone offered no camera. The
page now has a camera input and a gallery input; the type is checked by content in the page and here.
"""

import io
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from aitra.app.interfaces import Engines
from aitra.app.main import create_app
from aitra.app.photo_type import AVIF_BRANDS, HEIC_MESSAGE, HEIF_BRANDS, OTHER_MESSAGE, kind, refusal
from aitra.app.stubs import parse_split, read_receipt

STATIC = Path(__file__).resolve().parents[1] / "src" / "aitra" / "app" / "static"


def image_bytes(fmt: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 60), (240, 236, 225)).save(buf, fmt)
    return buf.getvalue()


def ftyp(brand: str) -> bytes:
    return b"\x00\x00\x00\x18ftyp" + brand.encode() + b"\x00\x00\x00\x00mif1heic"


@pytest.mark.parametrize("data, expected", [
    (image_bytes("JPEG"), "jpeg"), (image_bytes("PNG"), "png"), (image_bytes("WEBP"), "webp"),
    (ftyp("heic"), "heic"), (ftyp("mif1"), "heic"), (ftyp("HEVC"), "heic"), (ftyp("avif"), "avif"),
    (ftyp("isom"), "other"),  # an MP4 video
    (b"GIF89a" + b"\x00" * 10, "other"), (b"%PDF-1.7", "other"), (b"", "other"),
])
def test_kind(data, expected):
    assert kind(data[:16]) == expected
    assert (refusal(data[:16]) is None) == (expected in {"jpeg", "png", "webp"})


@pytest.fixture
def client_and_seen():
    seen = []

    def reader(path):
        seen.append((path.suffix, path.read_bytes()[:3]))
        return read_receipt(path)

    return TestClient(create_app(Engines.of(reader, parse_split, "test", "stub"))), seen


def test_camera_jpeg_is_read_whatever_its_name(client_and_seen):
    client, seen = client_and_seen
    jpeg = image_bytes("JPEG")
    for name, mime in [("1765880000000.jpg", "image/jpeg"), ("image", ""), ("IMG_1.heic", "image/heic")]:
        r = client.post("/api/read", files={"image": (name, jpeg, mime)})
        assert r.status_code == 200 and r.json()["receipt"]["items"]
    assert seen == [(".jpg", b"\xff\xd8\xff")] * 3
    assert client.post("/api/jobs/read", files={"image": ("a.png", image_bytes("PNG"), "image/png")}).status_code == 200


@pytest.mark.parametrize("data, message", [(ftyp("heic"), HEIC_MESSAGE), (ftyp("avif"), OTHER_MESSAGE),
                                           (b"%PDF-1.7 not a photo", OTHER_MESSAGE)])
@pytest.mark.parametrize("path", ["/api/read", "/api/jobs/read"])
def test_other_files_are_refused_before_reading(client_and_seen, data, message, path):
    client, seen = client_and_seen
    r = client.post(path, files={"image": ("photo.jpg", data, "image/jpeg")})  # the name says JPEG; the bytes do not
    assert r.status_code == 415 and r.json()["detail"] == message and not seen


def test_page_has_a_camera_input_and_a_gallery_input():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    camera = re.search(r'<input type="file" id="camera"[^>]*>', html).group()
    gallery = re.search(r'<input type="file" id="file"[^>]*>', html).group()
    assert 'accept="image/*"' in camera and 'capture="environment"' in camera
    assert "capture" not in gallery
    assert '<label for="camera">Chụp ảnh</label>' in html and ">Chọn ảnh có sẵn</label>" in html


def test_page_checks_the_same_types_with_the_same_messages():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    brands = lambda name: set(re.findall(r'"(\w+)"', re.search(rf"const {name} = new Set\(\[([^\]]*)\]\)", js).group(1)))  # noqa: E731
    assert brands("HEIF_BRANDS") == HEIF_BRANDS and brands("AVIF_BRANDS") == AVIF_BRANDS
    assert f'const HEIC_MESSAGE = "{HEIC_MESSAGE}";' in js and f'const OTHER_MESSAGE = "{OTHER_MESSAGE}";' in js
    assert '$("file").addEventListener("change", pickPhoto);' in js and '$("camera").addEventListener("change", pickPhoto);' in js
