"""Draw a sampled receipt as a printed thermal receipt (PIL, Windows TrueType fonts).

Every string drawn that matters for the label (merchant, item names, numbers) is taken from the
`Receipt`, so the label matches the pixels exactly. Item names that do not fit are wrapped, never cut.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from aitra.schema import Receipt

from .spec import Layout

FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"

# key -> (regular, bold or None). Only fonts that draw every needed glyph are used (see usable_fonts).
FONT_FILES: dict[str, tuple[str, str | None]] = {
    "arial": ("arial.ttf", "arialbd.ttf"),
    "arial_narrow": ("ARIALN.TTF", "ARIALNB.TTF"),
    "consolas": ("consola.ttf", "consolab.ttf"),
    "courier_new": ("cour.ttf", "courbd.ttf"),
    "lucida_console": ("lucon.ttf", None),
    "tahoma": ("tahoma.ttf", "tahomabd.ttf"),
    "verdana": ("verdana.ttf", "verdanab.ttf"),
    "times": ("times.ttf", "timesbd.ttf"),
    "segoe_ui": ("segoeui.ttf", "segoeuib.ttf"),
    "calibri": ("calibri.ttf", "calibrib.ttf"),
}

DOTS_PER_MM = 8  # 203 dpi thermal head
PRINT_WIDTH_MM = {58: 48, 80: 72}


@lru_cache(maxsize=None)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _font_path(key: str, bold: bool) -> tuple[str, bool]:
    """Path of the font file and whether bold must be faked with a stroke."""
    regular, bold_file = FONT_FILES[key]
    if bold and bold_file and (FONT_DIR / bold_file).exists():
        return str(FONT_DIR / bold_file), False
    return str(FONT_DIR / regular), bold


@lru_cache(maxsize=None)
def _missing_glyph(path: str) -> bytes:
    f = _font(path, 32)
    return bytes(f.getmask("\ue000"))  # private-use code point: drawn as .notdef


def font_supports(key: str, chars: str) -> bool:
    for bold in (False, True):
        path, _ = _font_path(key, bold)
        f = _font(path, 32)
        notdef = _missing_glyph(path)
        for c in set(chars) - {" "}:
            if bytes(f.getmask(c)) == notdef:
                return False
    return True


def usable_fonts(required_chars: str) -> list[str]:
    """Installed fonts (regular and bold) that draw every character in ``required_chars``."""
    out = []
    for key, (regular, _) in FONT_FILES.items():
        if (FONT_DIR / regular).exists() and font_supports(key, required_chars):
            out.append(key)
    return out


def format_money(value: int, num_format: str) -> str:
    s = f"{value:,}"
    if num_format == "dot":
        return s.replace(",", ".")
    if num_format == "plain":
        return s.replace(",", "")
    return s


def format_qty(q: float, num_format: str) -> str:
    if float(q).is_integer():
        return str(int(q))
    s = f"{q:g}"
    return s.replace(".", ",") if num_format == "dot" else s


@dataclass
class _Seg:
    text: str
    x: float
    anchor: str  # l | r | m (horizontal; text top at the row's y)
    bold: bool = False


@dataclass
class _Row:
    segs: list[_Seg]
    scale: float = 1.0
    rule: str | None = None  # separator character filling the width
    kind: str = "other"  # label: priced lines and totals; merchant; other (title, date, footer, rules)


class _Pen:
    def __init__(self, layout: Layout):
        self.layout = layout
        self.width = PRINT_WIDTH_MM[layout.paper_mm] * DOTS_PER_MM + 2 * 12
        self.margin = 12
        self.right = self.width - self.margin

    def font(self, bold: bool = False, scale: float = 1.0) -> tuple[ImageFont.FreeTypeFont, bool]:
        path, fake_bold = _font_path(self.layout.font, bold)
        return _font(path, round(self.layout.font_px * scale)), fake_bold

    def length(self, text: str, bold: bool = False, scale: float = 1.0) -> float:
        f, fake = self.font(bold, scale)
        return f.getlength(text) + (1 if fake else 0)

    def wrap(self, text: str, max_w: float, bold: bool = False, scale: float = 1.0) -> list[str]:
        lines, cur = [], ""
        for word in text.split(" "):
            cand = f"{cur} {word}" if cur else word
            if self.length(cand, bold, scale) <= max_w:
                cur = cand
                continue
            if cur:
                lines.append(cur)
            cur = word
            while self.length(cur, bold, scale) > max_w and len(cur) > 1:  # break an over-long word
                cut = len(cur)
                while cut > 1 and self.length(cur[:cut], bold, scale) > max_w:
                    cut -= 1
                lines.append(cur[:cut])
                cur = cur[cut:]
        if cur:
            lines.append(cur)
        return lines


def row_extents(row: _Row, pen: _Pen) -> list[tuple[float, float]]:
    """Horizontal [start, end] of each text segment in a row, sorted by start."""
    out = []
    for s in row.segs:
        w = pen.length(s.text, s.bold, row.scale)
        start = {"l": s.x, "r": s.x - w, "m": s.x - w / 2}[s.anchor]
        out.append((start, start + w))
    return sorted(out)


def row_overlaps(row: _Row, pen: _Pen) -> bool:
    """True if two segments are closer than one space, or a segment leaves the printable width."""
    ext = row_extents(row, pen)
    min_gap = pen.length(" ")
    if ext and (ext[0][0] < pen.margin - 0.5 or ext[-1][1] > pen.right + 0.5):
        return True
    return any(b[0] - a[1] < min_gap for a, b in zip(ext, ext[1:]))


def layout_rows(r: Receipt, L: Layout) -> tuple[list[_Row], dict, _Pen]:
    pen = _Pen(L)
    rows, info = _layout_rows(r, L, pen)
    return rows, info, pen


def _layout_rows(r: Receipt, L: Layout, pen: _Pen) -> tuple[list[_Row], dict]:
    rows: list[_Row] = []
    info: dict = {}
    lab = L.labels
    money = lambda v: format_money(v, L.num_format)  # noqa: E731
    center = pen.width / 2
    usable = pen.right - pen.margin
    gap = pen.length("  ")

    def centered(text: str, bold=False, scale=1.0, kind="other"):
        for line in pen.wrap(text, usable, bold, scale):
            rows.append(_Row([_Seg(line, center, "m", bold)], scale, kind=kind))

    def rule():
        rows.append(_Row([], rule=L.separator))

    def pair(label: str, value: str, bold=False, scale=1.0, kind="label"):
        if pen.length(label, bold, scale) + pen.length(value, bold, scale) + gap > usable:
            rows.append(_Row([_Seg(label, pen.margin, "l", bold)], scale, kind=kind))
            rows.append(_Row([_Seg(value, pen.right, "r", bold)], scale, kind=kind))
        else:
            rows.append(_Row([_Seg(label, pen.margin, "l", bold), _Seg(value, pen.right, "r", bold)], scale,
                             kind=kind))

    # Header
    if r.merchant:
        centered(r.merchant, bold=True, scale=1.3, kind="merchant")
    if L.title:
        centered(L.title, bold=True, scale=1.1)
    rows.append(_Row([_Seg(L.date_line, pen.margin, "l")]))
    if L.table_line:
        rows.append(_Row([_Seg(L.table_line, pen.margin, "l")]))
    rule()

    # Items
    show_unit = any(it.unit_price is not None for it in r.items)
    hdr = lambda key: pen.length(lab[key], bold=True) if L.show_header_row else 0  # noqa: E731  header is bold
    amount_w = max([pen.length(money(it.amount)) for it in r.items] + [hdr("amount")])
    qty_w = max([pen.length(format_qty(it.quantity, L.num_format)) for it in r.items] + [hdr("qty")])
    unit_w = max([pen.length(money(it.unit_price)) for it in r.items if it.unit_price is not None]
                 + [hdr("unit_price")]) if show_unit else 0
    amount_x = pen.right
    unit_x = amount_x - amount_w - gap
    qty_x = (unit_x - unit_w - gap) if show_unit else unit_x
    name_w = qty_x - qty_w - gap - pen.margin
    style = L.item_style
    if style == "columns" and name_w < 0.35 * usable:
        style = "two_line"
    info["item_style_effective"] = style

    if L.show_header_row:
        if style == "columns":
            segs = [_Seg(lab["item"], pen.margin, "l", True), _Seg(lab["qty"], qty_x, "r", True)]
            if show_unit:
                segs.append(_Seg(lab["unit_price"], unit_x, "r", True))
            segs.append(_Seg(lab["amount"], amount_x, "r", True))
        else:
            segs = [_Seg(lab["item"], pen.margin, "l", True), _Seg(lab["amount"], amount_x, "r", True)]
        header = _Row(segs)
        if row_overlaps(header, pen):  # does not fit the paper: print no header row
            info["header_dropped"] = True
        else:
            rows.append(header)
            rule()

    indent = pen.margin + pen.length("    ")
    for it in r.items:
        q = format_qty(it.quantity, L.num_format)
        if style == "columns":
            lines = pen.wrap(it.name, name_w)
            segs = [_Seg(lines[0], pen.margin, "l"), _Seg(q, qty_x, "r")]
            if it.unit_price is not None:
                segs.append(_Seg(money(it.unit_price), unit_x, "r"))
            segs.append(_Seg(money(it.amount), amount_x, "r"))
            rows.append(_Row(segs, kind="label"))
            rows.extend(_Row([_Seg(line, pen.margin, "l")], kind="label") for line in lines[1:])
        else:
            for line in pen.wrap(it.name, usable):
                rows.append(_Row([_Seg(line, pen.margin, "l")], kind="label"))
            left = f"{q} x {money(it.unit_price)}" if it.unit_price is not None else f"x{q}"
            rows.append(_Row([_Seg(left, indent, "l"), _Seg(money(it.amount), amount_x, "r")], kind="label"))
    rule()

    # Totals
    cur = L.currency_suffix
    if r.subtotal is not None:
        pair(lab["subtotal"], money(r.subtotal) + cur)
    if r.discount:
        pair(f"{lab['discount']} {L.discount_pct}%", "-" + money(r.discount) + cur)
    if r.service_fee:
        pair(f"{lab['service_fee']} {L.service_pct}%", money(r.service_fee) + cur)
    if L.vat_mode == "added":
        pair(f"{lab['vat']} {L.vat_rate}%", money(r.vat) + cur)
    pair(lab["total"], money(r.total) + cur, bold=True, scale=1.15)
    if L.vat_mode in ("included", "included_noline"):
        centered(f"({lab['vat_included_note']})", kind="label")
    if L.vat_mode == "included":
        pair(f"{lab['vat']} {L.vat_rate}%", money(r.vat))
    if L.footer:
        rule()
        centered(L.footer)
    return rows, info


def render_receipt(r: Receipt, layout: Layout, ink: int = 25, paper: int = 250) -> tuple[Image.Image, dict]:
    """Clean grayscale render of the receipt; returns the image and layout facts for the metadata.

    ``info["text_boxes"]`` maps "label" (priced lines and totals) and "merchant" to pixel boxes
    [x0, y0, x1, y1] of the text drawn for them; photo transforms use it to keep those visible.
    """
    pen = _Pen(layout)
    rows, info = _layout_rows(r, layout, pen)
    line_gap = round(layout.font_px * 0.35)

    def row_h(row: _Row) -> int:
        return round(layout.font_px * row.scale) + line_gap

    top = 20
    height = top + sum(row_h(row) for row in rows) + 30
    img = Image.new("L", (pen.width, height), paper)
    draw = ImageDraw.Draw(img)
    y = top
    boxes: dict[str, list[list[float]]] = {"label": [], "merchant": []}
    for row in rows:
        if row.kind in boxes and row.segs:
            fpx = layout.font_px * row.scale
            for x0, x1 in row_extents(row, pen):  # generous vertically: diacritics and descenders
                boxes[row.kind].append([x0 - 1, y - 0.35 * fpx, x1 + 1, y + 1.3 * fpx])
        if row.rule:
            f, _ = pen.font()
            n = max(1, int((pen.right - pen.margin) / max(1.0, f.getlength(row.rule))))
            draw.text((pen.width / 2, y), row.rule * n, font=f, fill=ink, anchor="ma")
        for seg in row.segs:
            f, fake_bold = pen.font(seg.bold, row.scale)
            draw.text((seg.x, y), seg.text, font=f, fill=ink, anchor=seg.anchor + "a",
                      stroke_width=1 if fake_bold else 0, stroke_fill=ink)
        y += row_h(row)
    boxes["font_px"] = layout.font_px  # type: ignore[assignment]
    info.update(width=pen.width, height=height, rows=len(rows), text_boxes=boxes)
    return img, info
