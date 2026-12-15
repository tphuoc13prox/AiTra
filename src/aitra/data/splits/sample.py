"""Fill seed patterns with sampled people and receipt items; compute the answer by code.

    ex = sample_example(rng, patterns, joiners, names, item_names)
    ex.sentence   # Phuoc's wording with slots filled (stage 1, no model involved)
    ex.truth      # SplitInstruction computed from the family semantics

No wording is invented here: words come from Phuoc's patterns and joiners, people from
Phuoc's name list, and item mentions are cut from the receipt item names themselves.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import lru_cache

from aitra.data.splits.families import FAMILIES, Fill, Partial
from aitra.data.splits.seeds import ROLES, SLOT_RE, SeedPattern
from aitra.parser.rules import DRINK_HEADS, NUMBER_WORDS, PHRASES, STOPWORDS, UNITS, is_drink
from aitra.parser.text import fold, has_diacritics, tokenize, tokens_equal
from aitra.schema import SplitInstruction, Treat

MAIN_FAMILIES = ("deu", "rieng", "con_lai", "sl", "sl_le", "nhom", "tru")
TREAT_FAMILIES = ("bao", "bao_mon", "bao_nuoc", "tra_phan")

# Amendment 2026-12-10, note 2: a drink-only treat's truth depends on is_drink() over noisy menu
# names, and S2's catalog has no drink/food category. So a bao_nuoc fill is drawn only on a receipt
# where every item is classified with confidence: a drink (is_drink, no food word) or a clear food
# (a food word, no drink word anywhere in the name). Anything else makes the receipt ambiguous.
FOOD_WORDS = (
    "cơm", "phở", "bún", "mì", "mỳ", "miến", "hủ tiếu", "cháo", "lẩu", "gà", "bò", "heo", "lợn", "cá", "tôm",
    "mực", "cua", "ghẹ", "ốc", "sò", "nghêu", "hàu", "lươn", "ếch", "dê", "vịt", "sườn", "thịt", "chả", "nem",
    "gỏi", "rau", "cải", "nấm", "đậu hũ", "đậu phụ", "trứng", "bánh", "xôi", "canh", "súp", "lòng", "khoai",
    "bắp", "kem", "salad", "pizza", "burger", "steak", "sushi", "sashimi", "kimbap", "ramen", "udon", "chicken",
    "beef", "pork", "fish", "rice", "noodle", "noodles", "soup", "fries", "cake", "bread", "shrimp", "squid",
    "frog", "hotpot",
)


def _has_phrase(name: str, phrases) -> bool:
    toks = [t for t in tokenize(name) if t.is_word]
    acc = has_diacritics(name)
    for ph in phrases:
        parts = ph.split()
        for i in range(len(toks) - len(parts) + 1):
            if all(tokens_equal(toks[i + k], parts[k], acc) for k in range(len(parts))):
                return True
    return False


@lru_cache(maxsize=None)
def item_kind(name: str) -> str | None:
    """'drink' | 'food' | None (not sure)."""
    food = _has_phrase(name, FOOD_WORDS)
    if is_drink(name):
        return None if food else "drink"
    if food and not _has_phrase(name, DRINK_HEADS):
        return "food"
    return None


def _n_rest(pattern: str) -> bool:
    """'{N} người còn lại' (N = the remaining people), as opposed to 'phần còn lại chia {N} người'."""
    f = " ".join(fold(pattern).lower().split())
    return any(k in f for k in ("{n} nguoi con lai", "{n} con lai", "{n} nguoi kia", "{n} ban con lai"))


@dataclass
class Example:
    items: list[str]
    quantities: list[float]
    sentence: str
    truth: SplitInstruction
    seed_ids: list[str]
    families: list[str]
    mentions: dict[int, str] = field(default_factory=dict)  # item index -> surface text used
    numbers: list[str] = field(default_factory=list)  # digits written into the sentence

    def to_json(self) -> dict:
        return {
            "items": self.items,
            "quantities": self.quantities,
            "sentence": self.sentence,
            "truth": self.truth.model_dump(exclude={"schema_version"}),
            "seed_ids": self.seed_ids,
            "families": self.families,
            "mentions": {str(k): v for k, v in self.mentions.items()},
        }


# A mention must not end on a word the parser reads as something else: "BAO TỬ ẾCH" cut to
# "bao" reads as a treat, "NGAO HAI CỒI" cut to "ngao hai" ends on the number "two".
_KEYWORD_WORDS = {ph for phrases in PHRASES.values() for ph in phrases if " " not in ph}
_BAD_LAST_WORDS = STOPWORDS | set(NUMBER_WORDS) | UNITS | _KEYWORD_WORDS


def _ok_mention(words: list[str]) -> bool:
    if any(any(c.isdigit() for c in w) for w in words):
        return False  # digits in a mention would be read as counts
    return words[-1].lower() not in _BAD_LAST_WORDS


def item_mention(rng: random.Random, idx: int, items: list[str]) -> str:
    """A way to refer to items[idx]: a word prefix of its name that no other item contains,
    and that does not end on a keyword, stop word, number or unit. SampleError if none exists."""
    words = [t.text for t in tokenize(items[idx]) if t.is_word]
    others = [" " + " ".join(t.folded for t in tokenize(n) if t.is_word) + " " for j, n in enumerate(items) if j != idx]
    options = []
    for k in range(1, len(words) + 1):
        cand = " ".join(words[:k])
        if _ok_mention(words[:k]) and not any(" " + fold(cand) + " " in o for o in others):
            options.append(cand)
    if not options:
        raise SampleError(f"no safe mention for item {idx}")
    # Favor short mentions, as people type them; keep the full name sometimes.
    weights = [1.0 / (i + 1) for i in range(len(options))]
    weights[-1] += 0.5
    return rng.choices(options, weights)[0].lower()


def _composition(rng: random.Random, total: int, k: int) -> list[int]:
    """Random split of ``total`` into ``k`` positive integers."""
    cuts = sorted(rng.sample(range(1, total), k - 1)) if k > 1 else []
    bounds = [0, *cuts, total]
    return [b - a for a, b in zip(bounds, bounds[1:])]


SL_EQUAL_REDRAW = 0.8


def _choose_counts(rng: random.Random, family: str, k: int, quantity: float, free_quantity: bool) -> tuple[list[int], float]:
    """Counts for sl (cover the line) or sl_le (less than the line), and the line's quantity."""
    if free_quantity:
        counts = [rng.choice([1, 1, 2, 2, 3, 4]) for _ in range(k)]
        if family == "sl" and k > 1 and len(set(counts)) == 1:
            counts[rng.randrange(k)] += 1  # equal counts would collapse to an equal split
        extra = rng.randint(1, 3) if family == "sl_le" else 0
        return counts, float(sum(counts) + extra)
    if quantity != int(quantity):
        raise SampleError("weighed line: no counts")
    q = int(quantity)
    if family == "sl":
        if q < k:
            raise SampleError("line quantity below the number of people")
        counts = _composition(rng, q, k)
        # Equal counts covering the line are canonically an equal split: no count signal. Keep only
        # about 1 in 5 of them (Amendment 2026-12-10, round 3), so most sl fills are unequal.
        if k > 1 and len(set(counts)) == 1 and rng.random() < SL_EQUAL_REDRAW:
            if q == k:
                raise SampleError("only an equal split fits this line")
            while len(set(counts)) == 1:
                counts = _composition(rng, q, k)
        return counts, float(q)
    if q <= k:
        raise SampleError("line quantity too small for a partial count")
    return _composition(rng, rng.randint(k, q - 1), k), float(q)


def _join(rng: random.Random, parts: list[str], joiners: list[str]) -> str:
    if len(parts) == 1:
        return parts[0]
    j = rng.choice(joiners)
    sep = j + " " if j in {",", ";"} else f" {j} "
    return sep.join(parts)


class SampleError(ValueError):
    pass


class DrinkReceiptError(SampleError):
    """A drink-only treat was drawn on a receipt with an unclassified item; retry with ``chosen``."""

    def __init__(self, chosen):
        super().__init__("bao_nuoc needs every item classified as drink or food")
        self.chosen = chosen


def drink_safe(items: list[str]) -> bool:
    """Every item classified with confidence, and at least one drink (bao_nuoc can be filled)."""
    kinds = [item_kind(n) for n in items]
    return all(kinds) and "drink" in kinds


def _fill_one(
    rng: random.Random,
    p: SeedPattern,
    role_names: dict[str, str],
    table: list[str],
    free_items: list[int],
    items: list[str],
    joiners: list[str],
    drinks: list[int],
    quantities: list[float],
    free_quantity: bool,
) -> tuple[str, Partial, dict[int, str], list[str]]:
    fam = FAMILIES[p.family]
    slots = set(p.slots)
    fill = Fill(table=table, role_names=role_names, drinks=drinks, quantities=quantities)
    mentions: dict[int, str] = {}

    def take(k: int, ok=lambda i: True) -> list[int]:
        pool = [i for i in free_items if not (fam.needs_drink and i in drinks) and ok(i)]
        if len(pool) < k:
            raise SampleError("not enough items")
        got = rng.sample(pool, k)
        for i in got:
            free_items.remove(i)
        return got

    counted = p.family in ("sl", "sl_le")
    if "MON" in slots:
        if counted and not free_quantity:
            # a counted line must hold enough units: >= people (sl), > people (sl_le), whole numbers
            n_sl = sum(1 for r in ROLES if f"SL_{r}" in slots)
            need = n_sl if p.family == "sl" else n_sl + 1
            fill.mon = take(1, lambda i: quantities[i] == int(quantities[i]) and quantities[i] >= need)
        else:
            fill.mon = take(1 if counted else rng.choice([1, 1, 1, 2]))
    for r in ROLES:
        if f"MON_{r}" in slots:
            fill.mon_role[r] = take(rng.choice([1, 1, 2, 2, 3]))
    sl_roles = [r for r in ROLES if f"SL_{r}" in slots]
    if sl_roles:
        if counted:
            i = fill.mon[0]
            counts, quantities[i] = _choose_counts(rng, p.family, len(sl_roles), quantities[i], free_quantity)
        else:  # {SL_X} outside sl/sl_le: just a number in the text, no meaning
            counts = [rng.choice([1, 2, 3]) for _ in sl_roles]
        fill.sl_role = dict(zip(sl_roles, counts))
    if fam.needs_drink and not drinks:
        raise SampleError("bao_nuoc needs a drink on the receipt")

    numbers: list[str] = []

    def render(slot: str) -> str:
        if slot in ROLES:
            return role_names[slot]
        if slot == "NGUOI":
            return _join(rng, rng.sample(table, len(table)), joiners)
        if slot == "N":
            # Amendment 2026-12-10, note 3: "{N} người còn lại" counts the people other than the
            # line's named roles (payer, covered person...); N < 2 makes no sense in any line.
            n = len(table) - (len(set(p.roles)) if _n_rest(p.pattern) else 0)
            if n < 2:
                raise SampleError("{N} would be below 2")
            numbers.append(str(n))
            return str(n)
        if slot == "MON" or slot.startswith("MON_"):
            idxs = fill.mon if slot == "MON" else fill.mon_role[slot[4:]]
            ms = []
            for i in idxs:
                mentions[i] = item_mention(rng, i, items)
                ms.append(mentions[i])
            return _join(rng, ms, joiners)
        if slot.startswith("SL_"):
            numbers.append(str(fill.sl_role[slot[3:]]))
            return str(fill.sl_role[slot[3:]])
        raise SampleError(f"unhandled slot {slot}")

    text = SLOT_RE.sub(lambda m: render(m.group(1)), p.pattern)
    return text, fam.build(fill, p), mentions, numbers


def sample_example(
    rng: random.Random,
    patterns: list[SeedPattern],
    joiners: list[str],
    names: list[str],
    items: list[str],
    quantities: list[float] | None = None,
    p_combo: float = 0.35,
    chosen: list[SeedPattern] | None = None,
) -> Example:
    """One synthetic pair: a main-family pattern, sometimes followed by a treat pattern.

    ``quantities`` are the receipt's printed quantities (S2 receipts). If None (dish-list
    fallback) every line is 1, except a counted line, whose quantity is chosen to fit the counts.
    """
    free_quantity = quantities is None
    qs = [1.0] * len(items) if quantities is None else [float(q) for q in quantities]
    main = [p for p in patterns if p.family in MAIN_FAMILIES] or patterns
    treats = [p for p in patterns if p.family in TREAT_FAMILIES]
    if chosen is None:
        chosen = [rng.choice(main)]
        if treats and chosen[0].family in MAIN_FAMILIES and rng.random() < p_combo:
            chosen.append(rng.choice(treats))
    if any(FAMILIES[p.family].needs_drink for p in chosen) and not drink_safe(items):
        raise DrinkReceiptError(list(chosen))

    roles = sorted({r for p in chosen for r in p.roles})
    has_nguoi = any("NGUOI" in p.slots for p in chosen)
    # A head count, or a treat line on its own (only in seed selection fills: "share the rest"),
    # implies a table beyond the named roles.
    has_n = any("N" in p.slots for p in chosen) or all(p.family in TREAT_FAMILIES for p in chosen)
    has_names = bool(roles) or has_nguoi
    n_people = len(roles) + (rng.randint(0, 3) if has_nguoi or has_n else 0)
    if has_nguoi or has_n:
        n_people = max(n_people, 2)
        if any(p.family in {"tru", "nhom"} for p in chosen):
            n_people = max(n_people, len(roles) + 1)  # someone outside the sharers / the excluded
    n_people = min(n_people, len(names))
    if n_people < len(roles) or (has_nguoi and n_people < 2):
        raise SampleError("not enough names")
    picked = rng.sample(names, n_people)
    role_names = dict(zip(roles, picked))
    table = picked if has_names else [f"Người {i + 1}" for i in range(rng.randint(2, 6))]
    if has_n and has_names and not has_nguoi:
        # people counted by {N} but never named: unnamed placeholders, as in a pure head count
        table = picked[:len(roles)] + [f"Người {i + 1}" for i in range(len(roles), n_people)]

    drinks = [i for i, n in enumerate(items) if is_drink(n)]
    free_items = list(range(len(items)))
    parts, mentions, numbers = [], {}, []
    merged = Partial()
    for p in chosen:
        text, part, ms, nums = _fill_one(rng, p, role_names, table, free_items, items, joiners, drinks, qs, free_quantity)
        parts.append(text)
        mentions.update(ms)
        numbers += nums
        merged.assignments.update(part.assignments)
        merged.default_people = part.default_people if part.default_people is not None else merged.default_people
        merged.treats += part.treats

    default = merged.default_people
    if default is not None and set(default) == set(table):
        default = None
    truth = SplitInstruction(
        people=table,
        assignments=[merged.assignments[i] for i in sorted(merged.assignments)],
        default_people=default,
        treats=[Treat(**t) for t in merged.treats],
    )
    return Example(
        items=list(items),
        quantities=qs,
        sentence=", ".join(parts),
        truth=truth,
        seed_ids=[p.id for p in chosen],
        families=[p.family for p in chosen],
        mentions=mentions,
        numbers=numbers,
    )
