"""Dish names and prices from the Smart Menu files (ADR-0004, D1).

Every item name and price on a synthetic receipt comes from here, never from a list written in code.
Source: https://github.com/vovanphuc/smartmenu (MIT), stored under ``EXTERNAL_DIR/smartmenu``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from aitra.paths import EXTERNAL_DIR

DEFAULT_MENU_DIR = EXTERNAL_DIR / "smartmenu"

MIN_PRICE, MAX_PRICE = 5_000, 2_000_000
MIN_NAME_LEN, MAX_NAME_LEN = 3, 40

_PRICE_RE = re.compile(r"^\s*(\d{1,3}(?:[.,]\d{3})+|\d+)\s*(k|K|đ|d|vnd|VND)?\b")


def parse_price(text: str) -> int | None:
    """Parse a menu price such as '79k', '30', '240.000 /phần' into VND; None if not a price.

    Menus print thousands without the zeros ('30' = 30,000 ₫), so values below 1,000 are scaled.
    """
    m = _PRICE_RE.match(text or "")
    if not m:
        return None
    digits = re.sub(r"[.,]", "", m.group(1))
    value = int(digits)
    if m.group(2) in ("k", "K") or value < 1000:
        value *= 1000
    if not MIN_PRICE <= value <= MAX_PRICE:
        return None
    return value


def _clean_name(name: str) -> str | None:
    name = " ".join(name.split())
    if not MIN_NAME_LEN <= len(name) <= MAX_NAME_LEN:
        return None
    if not any(ch.isalpha() for ch in name):
        return None
    return name


@dataclass
class Catalog:
    names: list[str]  # Vietnamese names, as listed in the source (upper case)
    english: dict[str, str]  # Vietnamese name -> English name from the source dictionary
    prices: dict[str, list[int]]  # name -> menu prices seen for it
    price_pool: list[int]  # every parsed menu price
    first_word_prices: dict[str, list[int]] = field(default_factory=dict)
    short_words: list[str] = field(default_factory=list)  # short food words for shop names
    files_sha256: dict[str, str] = field(default_factory=dict)

    def price_for(self, name: str, rng: random.Random) -> int:
        """The dish's own menu price if known, else a price of dishes sharing its first word, else any."""
        if name in self.prices:
            return rng.choice(self.prices[name])
        first = name.split()[0]
        pool = self.first_word_prices.get(first)
        if pool and len(pool) >= 3:
            return rng.choice(pool)
        return rng.choice(self.price_pool)

    def restrict_chars(self, allowed: set[str]) -> "Catalog":
        """Drop names (in any casing) containing characters the fonts cannot draw."""

        def ok(s: str) -> bool:
            return all(c in allowed for c in s + s.lower())

        names = [n for n in self.names if ok(n)]
        english = {k: v for k, v in self.english.items() if ok(v)}
        words = [w for w in self.short_words if ok(w)]
        return Catalog(names, english, self.prices, self.price_pool, self.first_word_prices, words, self.files_sha256)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_catalog(menu_dir: Path | str = DEFAULT_MENU_DIR) -> Catalog:
    menu_dir = Path(menu_dir)
    dict_path = menu_dir / "dict_translate.json"
    if not dict_path.exists():
        raise FileNotFoundError(f"{dict_path} missing; see ADR-0004 for the download")
    shas = {"dict_translate.json": _sha256(dict_path)}

    raw = json.loads(dict_path.read_text(encoding="utf-8"))
    english: dict[str, str] = {}
    for vi, en in raw.items():
        vi_c, en_c = _clean_name(vi), _clean_name(en or "")
        if vi_c:
            english.setdefault(vi_c, en_c or "")

    prices: dict[str, list[int]] = {}
    for path in sorted((menu_dir / "ground_truth").glob("*.csv")):
        shas[f"ground_truth/{path.name}"] = _sha256(path)
        with path.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                name = _clean_name(row.get("VietnameseName", ""))
                price = parse_price(row.get("Price", ""))
                if name and price:
                    prices.setdefault(name, []).append(price)
                    english.setdefault(name, "")

    names = sorted(english)
    price_pool = sorted(p for ps in prices.values() for p in ps)
    if not price_pool:
        raise ValueError(f"no prices parsed from {menu_dir / 'ground_truth'}")
    first_word: dict[str, list[int]] = {}
    for name, ps in prices.items():
        first_word.setdefault(name.split()[0], []).extend(ps)

    short_words: list[str] = []
    sw_path = menu_dir / "short_food_name.txt"
    if sw_path.exists():
        shas["short_food_name.txt"] = _sha256(sw_path)
        short_words = sorted({w.strip() for w in sw_path.read_text(encoding="utf-8").splitlines() if w.strip()})

    english = {k: v for k, v in english.items() if v}
    return Catalog(names, english, prices, price_pool, first_word, short_words, shas)
