"""Receipt item lists for the split generator.

Preferred source: S2's synthetic receipt labels (``Receipt`` JSON files), so the parser trains
on the same item names the reader is trained to output. Fallback: a dish-name list (one name
per line, or JSONL with a "name" field), e.g. S2's Viet-Menu extract, sampled into receipts.
Paths are agreed through the coordinator; nothing here downloads data.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from aitra.parser.rules import is_drink
from aitra.schema import Receipt


def load_receipt_item_lists(folder: Path, ids: set[str] | None = None) -> list[list[tuple[str, float]]]:
    """(name, printed quantity) per line, one list per receipt; only files whose stem is in ``ids`` if given."""
    lists = []
    for f in sorted(Path(folder).rglob("*.json")):
        if ids is not None and f.stem not in ids:
            continue
        try:
            r = Receipt.model_validate_json(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        lists.append([(it.name, it.quantity) for it in r.items])
    return lists


def load_dish_names(path: Path) -> list[str]:
    path = Path(path)
    names: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = json.loads(line).get("name", "") if path.suffix == ".jsonl" else line
        if name and name not in names:
            names.append(name)
    return names


class ItemSampler:
    """Yields item-name lists: whole receipts if given, else dishes sampled into a fake receipt."""

    def __init__(self, rng: random.Random, receipts: list[list[tuple[str, float]]] | None = None, dishes: list[str] | None = None,
                 min_items: int = 3, max_items: int = 10, p_drink: float = 0.8):
        if not receipts and not dishes:
            raise ValueError("need receipts or dishes")
        self.rng = rng
        self.receipts = [r for r in (receipts or []) if len(r) >= 2]
        self.dishes = dishes or []
        self.drinks = [d for d in self.dishes if is_drink(d)]
        self.foods = [d for d in self.dishes if not is_drink(d)]
        self.min_items, self.max_items, self.p_drink = min_items, max_items, p_drink

    def sample(self) -> tuple[list[str], list[float] | None]:
        """Item names, and their quantities (None for dish-list receipts: the sampler picks them)."""
        if self.receipts:
            r = self.rng.choice(self.receipts)
            return [n for n, _ in r], [q for _, q in r]
        k = self.rng.randint(self.min_items, self.max_items)
        n_drink = 0
        if self.drinks and self.rng.random() < self.p_drink:
            n_drink = min(len(self.drinks), self.rng.randint(1, max(1, k // 3)))
        n_food = min(len(self.foods), k - n_drink)
        out = self.rng.sample(self.foods, n_food) + self.rng.sample(self.drinks, n_drink)
        self.rng.shuffle(out)
        return out, None
