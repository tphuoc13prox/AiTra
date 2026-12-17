"""What kind of image a file is, from its first bytes; the name and the browser's type are not trusted.

The readers open JPEG, PNG and WebP. HEIC/HEIF (iPhones, and Samsung phones with "high efficiency"
photos) would need a new dependency, so it is refused with a message that says what to do. The page
runs the same check before sending (app.js, ``photoKind``); this one also covers any other client.
"""

from __future__ import annotations

# ISO BMFF brands of HEIF images (ISO/IEC 23008-12) and AVIF.
HEIF_BRANDS = frozenset({"heic", "heix", "hevc", "hevx", "heim", "heis", "hevm", "hevs", "mif1", "msf1"})
AVIF_BRANDS = frozenset({"avif", "avis"})
SUFFIX = {"jpeg": ".jpg", "png": ".png", "webp": ".webp"}

HEIC_MESSAGE = ("Ảnh này là HEIC/HEIF, app chưa đọc được. Bấm “Chụp ảnh” để chụp thẳng, "
                "hoặc chọn một ảnh JPG/PNG.")
OTHER_MESSAGE = "File này không phải ảnh JPG, PNG hoặc WebP, app chưa đọc được. Bấm “Chụp ảnh” để chụp thẳng."


def kind(head: bytes) -> str:
    """"jpeg", "png", "webp", "heic", "avif" or "other", from at least the first 12 bytes."""
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[4:8] == b"ftyp":
        brand = head[8:12].decode("latin-1").lower()
        return "heic" if brand in HEIF_BRANDS else "avif" if brand in AVIF_BRANDS else "other"
    return "other"


def refusal(head: bytes) -> str | None:
    """Why the app cannot read this file, or None when it can."""
    k = kind(head)
    return None if k in SUFFIX else HEIC_MESSAGE if k == "heic" else OTHER_MESSAGE
