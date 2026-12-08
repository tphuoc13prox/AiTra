"""Tests for the synthetic receipt generator (S2).

The tiny catalogue below is test scaffolding only: it never reaches training data.
Tests that need the real Smart Menu files or Windows fonts skip when those are missing.
"""

import hashlib
import json
import random
from fractions import Fraction
from pathlib import Path

import pytest

from aitra.data.receipts.catalog import Catalog, load_catalog, parse_price
from aitra.data.receipts.generate import DEFAULT_MENU_DIR, check_dir, generate, load_field_labels, make_sample, prepare
from aitra.data.receipts.render import format_money, format_qty, usable_fonts
from aitra.data.receipts.spec import arithmetic_errors, round_half_up, round_step, sample_receipt
from aitra.schema import LineItem, Receipt

HAVE_MENU = (DEFAULT_MENU_DIR / "dict_translate.json").exists()
FONTS = usable_fonts("ĐđƯưƠơẠạỆệ")
needs_fonts = pytest.mark.skipif(not FONTS, reason="no Vietnamese-capable TrueType font installed")
needs_menu = pytest.mark.skipif(not HAVE_MENU, reason="Smart Menu files not downloaded (ADR-0004)")


def toy_catalog() -> Catalog:
    names = [f"TEST ITEM {i}" for i in range(30)]
    prices = {n: [5000 * (i + 1)] for i, n in enumerate(names[:10])}
    return Catalog(names, {n: f"ENGLISH {n}" for n in names[:5]}, prices,
                   sorted(p for ps in prices.values() for p in ps), {}, ["ABC", "XYZ"])


@pytest.mark.parametrize("text,value", [
    ("79k", 79000), ("30", 30000), ("240.000 /phần", 240000), ("1,200,000", 1200000),
    ("45.000đ", 45000), ("NOT GIVEN", None), ("", None), ("3", None),
])
def test_parse_price(text, value):
    assert parse_price(text) == value


def test_rounding():
    assert round_half_up(Fraction(5, 2)) == 3 and round_half_up(2.4) == 2
    assert round_step(12_500, 1000) == 13_000 and round_step(12_499, 1000) == 12_000
    assert round_step(Fraction(69_888), 100) == 69_900


def test_format_numbers():
    assert format_money(1234567, "dot") == "1.234.567"
    assert format_money(1234567, "comma") == "1,234,567"
    assert format_money(1234567, "plain") == "1234567"
    assert format_qty(2.0, "dot") == "2" and format_qty(1.5, "dot") == "1,5" and format_qty(1.5, "comma") == "1.5"


def test_arithmetic_errors_catches_mistakes():
    good = Receipt(items=[LineItem(name="a", quantity=2, unit_price=10000, amount=20000)],
                   subtotal=20000, vat=2000, total=22000)
    assert arithmetic_errors(good) == []
    assert arithmetic_errors(good.model_copy(update={"total": 21000}))
    assert arithmetic_errors(good.model_copy(update={"subtotal": 19000}))
    incl = good.model_copy(update={"vat_included": True, "total": 20000})
    assert arithmetic_errors(incl) == []


def test_sampled_receipts_are_consistent_and_valid():
    cat, labels = toy_catalog(), load_field_labels()
    seen_modes = set()
    for i in range(500):
        r, layout = sample_receipt(random.Random(i), cat, labels, ["arial"])
        Receipt.model_validate_json(r.model_dump_json())  # survives a JSON round trip
        assert arithmetic_errors(r) == [], (i, r)
        assert all(it.name.upper() in {n.upper() for n in cat.names} | {e.upper() for e in cat.english.values()}
                   for it in r.items)
        seen_modes.add(layout.vat_mode)
        if r.discount or r.service_fee or layout.vat_mode == "added":
            assert r.subtotal is not None
    assert seen_modes == {"none", "added", "included", "included_noline"}


def test_sampling_is_seeded():
    cat, labels = toy_catalog(), load_field_labels()
    a = sample_receipt(random.Random("s"), cat, labels, ["arial"])
    b = sample_receipt(random.Random("s"), cat, labels, ["arial"])
    assert a[0] == b[0] and a[1] == b[1]


@needs_fonts
def test_render_is_reproducible():
    cat, labels = toy_catalog(), load_field_labels()
    _, img1, meta1 = make_sample(3, 7, cat, labels, FONTS, "light")
    _, img2, meta2 = make_sample(3, 7, cat, labels, FONTS, "light")
    assert meta1 == meta2
    assert hashlib.sha256(img1.tobytes()).digest() == hashlib.sha256(img2.tobytes()).digest()


@needs_fonts
def test_rendered_rows_do_not_overlap():
    from aitra.data.receipts.render import layout_rows, row_extents, row_overlaps

    cat, labels = toy_catalog(), load_field_labels()
    headers = 0
    for i in range(300):
        r, layout = sample_receipt(random.Random(f"ov-{i}"), cat, labels, FONTS)
        rows, info, pen = layout_rows(r, layout)
        for row in rows:
            assert not row_overlaps(row, pen), (i, layout.font, layout.paper_mm, [s.text for s in row.segs],
                                                row_extents(row, pen))
        headers += layout.show_header_row and not info.get("header_dropped")
    assert headers > 50  # the header row is still printed most of the time


def test_perspective_coeffs_map_points():
    from aitra.data.receipts.noise import perspective_coeffs

    src = [(0, 0), (100, 0), (100, 200), (0, 200)]
    dst = [(5, 3), (110, 8), (104, 215), (-2, 207)]
    a, b, c, d, e, f, g, h = perspective_coeffs(dst, src)
    for (x, y), (u, v) in zip(dst, src):
        den = g * x + h * y + 1
        assert abs((a * x + b * y + c) / den - u) < 1e-6 and abs((d * x + e * y + f) / den - v) < 1e-6


def test_remap_identity_and_fill():
    import numpy as np

    from aitra.data.receipts.noise import remap

    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    yy, xx = np.mgrid[0:3, 0:4].astype(np.float32)
    assert np.allclose(remap(arr, yy, xx, -1), arr)
    assert np.allclose(remap(arr, yy, xx + 10, -1), -1)


@pytest.mark.parametrize("level", ["none", "light", "heavy", "mixed"])
def test_degrade_levels_are_seeded(level):
    import numpy as np
    from PIL import Image

    from aitra.data.receipts.noise import degrade

    img = Image.new("L", (120, 200), 245)
    img.paste(30, (20, 40, 100, 60))  # a dark "text" bar
    a, pa = degrade(img, np.random.default_rng(5), level)
    b, pb = degrade(img, np.random.default_rng(5), level)
    assert a.mode == "RGB" and pa == pb and a.tobytes() == b.tobytes()
    assert pa["level"] in ("none", "light", "heavy")


def test_split_is_stable_and_near_fraction():
    from aitra.data.receipts.generate import split_of

    splits = [split_of(1207, i, 0.1) for i in range(5000)]
    assert 0.08 < splits.count("dev") / len(splits) < 0.12
    assert splits[:100] == [split_of(1207, i, 0.1) for i in range(100)]
    assert all(split_of(1, i, 0.0) == "train" for i in range(50))


@needs_menu
@needs_fonts
def test_review_guard_blocks_large_sets(tmp_path: Path, monkeypatch):
    import aitra.data.receipts.generate as gen

    assert not load_field_labels()["_status"].upper().startswith("PROVISIONAL")  # approved (ADR-0004 D3)
    provisional = {**load_field_labels(), "_status": "PROVISIONAL - test"}
    monkeypatch.setattr(gen, "load_field_labels", lambda: provisional)
    with pytest.raises(RuntimeError, match="provisional"):
        generate(tmp_path, n=51, seed=1)


@needs_menu
@needs_fonts
def test_generate_heavy_with_splits(tmp_path: Path):
    m = generate(tmp_path, n=12, seed=3, noise="mixed", dev_fraction=0.5)
    assert check_dir(tmp_path) == []
    assert m["splits"]["train"] + m["splits"]["dev"] == 12 and m["splits"]["dev"] > 0
    meta = [json.loads(l) for l in (tmp_path / "meta.jsonl").read_text(encoding="utf-8").splitlines()]
    dev = (tmp_path / "splits" / "dev.txt").read_text(encoding="utf-8").split()
    assert sorted(x["id"] for x in meta if x["split"] == "dev") == sorted(dev)


@needs_menu
def test_real_catalog_loads():
    cat = load_catalog()
    assert len(cat.names) > 5000 and len(cat.price_pool) > 300
    assert all(5000 <= p <= 2_000_000 for p in cat.price_pool)


@needs_menu
@needs_fonts
def test_generate_small_set(tmp_path: Path):
    m = generate(tmp_path, n=6, seed=11)
    assert check_dir(tmp_path) == []
    assert len(list((tmp_path / "images").glob("*.jpg"))) == 6
    assert m["provenance"]["seed"] == 11 and m["count"] == 6
    meta = [json.loads(l) for l in (tmp_path / "meta.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["index"] for x in meta] == list(range(6))
    # Same seed again -> identical labels.
    again = tmp_path / "again"
    generate(again, n=6, seed=11)
    for p in (tmp_path / "labels").glob("*.json"):
        assert p.read_bytes() == (again / "labels" / p.name).read_bytes()


@needs_menu
@needs_fonts
def test_catalog_names_drawable():
    cat, _, fonts = prepare()
    assert fonts and len(cat.names) > 5000
