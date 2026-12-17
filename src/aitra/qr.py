"""A small QR Code encoder: byte mode, error correction level M, versions 1-10, drawn as SVG.

Written for VietQR (``aitra.vietqr``), whose payloads are 60-160 ASCII characters, so the app needs no
QR library and nothing leaves the machine. Follows ISO/IEC 18004; the steps are those of Project
Nayuki's public-domain-style reference description (https://www.nayuki.io/page/qr-code-generator-library).
Tests decode the output with OpenCV.
"""

from __future__ import annotations

MAX_VERSION = 10
# Level M, versions 1..10: error correction codewords per block and number of blocks (ISO/IEC 18004 table 9).
_ECC_PER_BLOCK = (10, 16, 26, 18, 24, 16, 18, 22, 22, 26)
_BLOCKS = (1, 1, 1, 2, 2, 4, 4, 4, 5, 5)
_FORMAT_M = 0  # level M's two format bits


class QrError(ValueError):
    pass


def _raw_modules(ver: int) -> int:
    n = (16 * ver + 128) * ver + 64
    if ver >= 2:
        align = ver // 7 + 2
        n -= (25 * align - 10) * align - 55
        if ver >= 7:
            n -= 36
    return n


def _data_capacity(ver: int) -> int:
    return _raw_modules(ver) // 8 - _ECC_PER_BLOCK[ver - 1] * _BLOCKS[ver - 1]


def _gf_mul(x: int, y: int) -> int:
    z = 0
    for i in reversed(range(8)):
        z = (z << 1) ^ ((z >> 7) * 0x11D)
        z ^= ((y >> i) & 1) * x
    return z


def _rs_divisor(degree: int) -> list[int]:
    out = [0] * (degree - 1) + [1]
    root = 1
    for _ in range(degree):
        for j in range(degree):
            out[j] = _gf_mul(out[j], root)
            if j + 1 < degree:
                out[j] ^= out[j + 1]
        root = _gf_mul(root, 2)
    return out


def _rs_remainder(data: list[int], divisor: list[int]) -> list[int]:
    out = [0] * len(divisor)
    for b in data:
        factor = b ^ out.pop(0)
        out.append(0)
        for i, c in enumerate(divisor):
            out[i] ^= _gf_mul(c, factor)
    return out


def _codewords(data: bytes, ver: int) -> list[int]:
    bits: list[int] = []

    def put(value: int, n: int) -> None:
        bits.extend((value >> i) & 1 for i in reversed(range(n)))

    put(0b0100, 4)  # byte mode
    put(len(data), 8 if ver < 10 else 16)
    for b in data:
        put(b, 8)
    cap = _data_capacity(ver) * 8
    put(0, min(4, cap - len(bits)))
    put(0, -len(bits) % 8)
    words = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    pad = 0xEC
    while len(words) < cap // 8:
        words.append(pad)
        pad ^= 0xEC ^ 0x11

    nblocks, ecc = _BLOCKS[ver - 1], _ECC_PER_BLOCK[ver - 1]
    raw = _raw_modules(ver) // 8
    nshort, short_len = nblocks - raw % nblocks, raw // nblocks
    div = _rs_divisor(ecc)
    blocks, k = [], 0
    for i in range(nblocks):
        dat = words[k:k + short_len - ecc + (0 if i < nshort else 1)]
        k += len(dat)
        block = dat + ([0] if i < nshort else []) + _rs_remainder(dat, div)
        blocks.append(block)
    out = []
    for i in range(len(blocks[0])):
        for j, b in enumerate(blocks):
            if i != short_len - ecc or j >= nshort:  # skip the short blocks' padding
                out.append(b[i])
    return out


class _Grid:
    def __init__(self, ver: int):
        self.ver, self.size = ver, ver * 4 + 17
        self.dark = [[False] * self.size for _ in range(self.size)]
        self.fixed = [[False] * self.size for _ in range(self.size)]

    def set(self, x: int, y: int, dark: bool) -> None:
        self.dark[y][x] = dark
        self.fixed[y][x] = True

    def draw_patterns(self) -> None:
        n = self.size
        for i in range(n):
            self.set(6, i, i % 2 == 0)
            self.set(i, 6, i % 2 == 0)
        for cx, cy in ((3, 3), (n - 4, 3), (3, n - 4)):
            for dy in range(-4, 5):
                for dx in range(-4, 5):
                    if 0 <= cx + dx < n and 0 <= cy + dy < n:
                        self.set(cx + dx, cy + dy, max(abs(dx), abs(dy)) not in (2, 4))
        pos = self.alignment_positions()
        last = len(pos) - 1
        for i, a in enumerate(pos):
            for j, b in enumerate(pos):
                if (i, j) in ((0, 0), (0, last), (last, 0)):
                    continue
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        self.set(a + dx, b + dy, max(abs(dx), abs(dy)) != 1)
        self.draw_format(0)  # reserve; drawn again with the chosen mask
        if self.ver >= 7:
            rem = self.ver
            for _ in range(12):
                rem = (rem << 1) ^ ((rem >> 11) * 0x1F25)
            bits = self.ver << 12 | rem
            for i in range(18):
                a, b = n - 11 + i % 3, i // 3
                self.set(a, b, (bits >> i) & 1 == 1)
                self.set(b, a, (bits >> i) & 1 == 1)

    def alignment_positions(self) -> list[int]:
        if self.ver == 1:
            return []
        align = self.ver // 7 + 2
        step = (self.ver * 4 + align * 2 + 1) // (align * 2 - 2) * 2
        return [6] + sorted(self.size - 7 - i * step for i in range(align - 1))

    def draw_format(self, mask: int) -> None:
        data = _FORMAT_M << 3 | mask
        rem = data
        for _ in range(10):
            rem = (rem << 1) ^ ((rem >> 9) * 0x537)
        bits = (data << 10 | rem) ^ 0x5412
        bit = lambda i: (bits >> i) & 1 == 1  # noqa: E731
        n = self.size
        for i in range(6):
            self.set(8, i, bit(i))
        self.set(8, 7, bit(6))
        self.set(8, 8, bit(7))
        self.set(7, 8, bit(8))
        for i in range(9, 15):
            self.set(14 - i, 8, bit(i))
        for i in range(8):
            self.set(n - 1 - i, 8, bit(i))
        for i in range(8, 15):
            self.set(8, n - 15 + i, bit(i))
        self.set(8, n - 8, True)

    def draw_data(self, words: list[int]) -> None:
        n, i, right = self.size, 0, self.size - 1
        while right >= 1:
            if right == 6:
                right = 5
            for vert in range(n):
                for j in range(2):
                    x = right - j
                    y = n - 1 - vert if (right + 1) & 2 == 0 else vert
                    if not self.fixed[y][x] and i < len(words) * 8:
                        self.dark[y][x] = (words[i >> 3] >> (7 - (i & 7))) & 1 == 1
                        i += 1
            right -= 2

    def apply_mask(self, mask: int) -> None:
        rule = (lambda x, y: (x + y) % 2 == 0, lambda x, y: y % 2 == 0, lambda x, y: x % 3 == 0,
                lambda x, y: (x + y) % 3 == 0, lambda x, y: (x // 3 + y // 2) % 2 == 0,
                lambda x, y: x * y % 2 + x * y % 3 == 0, lambda x, y: (x * y % 2 + x * y % 3) % 2 == 0,
                lambda x, y: ((x + y) % 2 + x * y % 3) % 2 == 0)[mask]
        for y in range(self.size):
            for x in range(self.size):
                if not self.fixed[y][x] and rule(x, y):
                    self.dark[y][x] = not self.dark[y][x]

    def penalty(self) -> int:
        n, score = self.size, 0
        lines = ["".join("1" if d else "0" for d in row) for row in self.dark]
        lines += ["".join("1" if self.dark[y][x] else "0" for y in range(n)) for x in range(n)]
        for s in lines:
            run = 1
            for a, b in zip(s, s[1:]):
                if a == b:
                    run += 1
                else:
                    score += 3 + run - 5 if run >= 5 else 0
                    run = 1
            score += 3 + run - 5 if run >= 5 else 0
            edged = "0000" + s + "0000"  # the quiet zone is light
            for pat in ("10111010000", "00001011101"):
                score += 40 * sum(1 for k in range(len(edged) - 10) if edged.startswith(pat, k))
        for y in range(n - 1):
            for x in range(n - 1):
                c = self.dark[y][x]
                if c == self.dark[y][x + 1] == self.dark[y + 1][x] == self.dark[y + 1][x + 1]:
                    score += 3
        dark = sum(map(sum, self.dark))
        total = n * n
        score += 10 * ((abs(dark * 20 - total * 10) + total - 1) // total - 1)
        return score


def encode(text: str) -> list[list[bool]]:
    """Modules of the smallest QR code (level M) holding ``text`` as UTF-8; True = dark."""
    data = text.encode("utf-8")
    ver = next((v for v in range(1, MAX_VERSION + 1) if len(data) + (2 if v < 10 else 3) <= _data_capacity(v)), None)
    if ver is None:
        raise QrError(f"{len(data)} bytes do not fit in a version {MAX_VERSION} QR code")
    words = _codewords(data, ver)
    best = None
    for mask in range(8):
        g = _Grid(ver)
        g.draw_patterns()
        g.draw_data(words)
        g.apply_mask(mask)
        g.draw_format(mask)
        p = g.penalty()
        if best is None or p < best[0]:
            best = (p, g)
    return best[1].dark


def svg(text: str, border: int = 4) -> str:
    """The QR code as a small SVG; scales to any size (``width: 100%``)."""
    m = encode(text)
    n = len(m) + 2 * border
    d = "".join(f"M{x + border},{y + border}h1v1h-1z" for y, row in enumerate(m) for x, dark in enumerate(row) if dark)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {n} {n}" shape-rendering="crispEdges">'
            f'<rect width="{n}" height="{n}" fill="#fff"/><path d="{d}" fill="#000"/></svg>')
