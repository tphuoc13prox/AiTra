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

from aitra.data.splits.families import FAMILIES, Fill, Partial
from aitra.data.splits.seeds import ROLES, SLOT_RE, SeedPattern
from aitra.parser.rules import is_drink
from aitra.parser.text import fold, tokenize
from aitra.schema import Assignment, SplitInstruction, Treat

MAIN_FAMILIES = ("deu", "rieng", "con_lai", "sl", "nhom", "tru")
TREAT_FAMILIES = ("bao", "bao_mon", "bao_nuoc", "tra_phan")


@dataclass
class Example:
    items: list[str]
    sentence: str
    truth: SplitInstruction
    seed_ids: list[str]
    families: list[str]
    mentions: dict[int, str] = field(default_factory=dict)  # item index -> surface text used
    numbers: list[str] = field(default_factory=list)  # digits written into the sentence

    def to_json(self) -> dict:
        return {
            "items": self.items,
            "sentence": self.sentence,
            "truth": self.truth.model_dump(exclude={"schema_version"}),
            "seed_ids": self.seed_ids,
            "families": self.families,
            "mentions": {str(k): v for k, v in self.mentions.items()},
        }


def item_mention(rng: random.Random, idx: int, items: list[str]) -> str:
    """A way to refer to items[idx]: a word prefix of its name that no other item contains."""
    words = [t.text for t in tokenize(items[idx]) if t.is_word]
    others = [" " + " ".join(t.folded for t in tokenize(n) if t.is_word) + " " for j, n in enumerate(items) if j != idx]
    options = []
    for k in range(1, len(words) + 1):
        cand = " ".join(words[:k])
        if not any(" " + fold(cand) + " " in o for o in others):
            options.append(cand)
    if not options:
        options = [" ".join(words)]
    # Favor short mentions, as people type them; keep the full name sometimes.
    weights = [1.0 / (i + 1) for i in range(len(options))]
    weights[-1] += 0.5
    return rng.choices(options, weights)[0].lower()


def _join(rng: random.Random, parts: list[str], joiners: list[str]) -> str:
    if len(parts) == 1:
        return parts[0]
    j = rng.choice(joiners)
    sep = j + " " if j in {",", ";"} else f" {j} "
    return sep.join(parts)


class SampleError(ValueError):
    pass


def _fill_one(
    rng: random.Random,
    p: SeedPattern,
    role_names: dict[str, str],
    table: list[str],
    free_items: list[int],
    items: list[str],
    joiners: list[str],
    drinks: list[int],
) -> tuple[str, Partial, dict[int, str], list[str]]:
    fam = FAMILIES[p.family]
    slots = set(p.slots)
    fill = Fill(table=table, role_names=role_names, drinks=drinks)
    mentions: dict[int, str] = {}

    def take(k: int) -> list[int]:
        pool = [i for i in free_items if not (fam.needs_drink and i in drinks)]
        if len(pool) < k:
            raise SampleError("not enough items")
        got = rng.sample(pool, k)
        for i in got:
            free_items.remove(i)
        return got

    if "MON" in slots:
        fill.mon = take(1 if p.family == "sl" else rng.choice([1, 1, 1, 2]))
    for r in ROLES:
        if f"MON_{r}" in slots:
            fill.mon_role[r] = take(rng.choice([1, 1, 2, 2, 3]))
        if f"SL_{r}" in slots:
            fill.sl_role[r] = rng.choice([1, 1, 2, 2, 3, 4])
    if fam.needs_drink and not drinks:
        raise SampleError("bao_nuoc needs a drink on the receipt")
    if p.family == "sl" and len(set(fill.sl_role.values())) == 1:
        # equal quantities would collapse to an equal split; make the weights informative
        r = rng.choice(sorted(fill.sl_role))
        fill.sl_role[r] += 1

    numbers: list[str] = []

    def render(slot: str) -> str:
        if slot in ROLES:
            return role_names[slot]
        if slot == "NGUOI":
            return _join(rng, rng.sample(table, len(table)), joiners)
        if slot == "N":
            numbers.append(str(len(table)))
            return str(len(table))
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
    p_combo: float = 0.35,
) -> Example:
    """One synthetic pair: a main-family pattern, sometimes followed by a treat pattern."""
    main = [p for p in patterns if p.family in MAIN_FAMILIES] or patterns
    treats = [p for p in patterns if p.family in TREAT_FAMILIES]
    chosen = [rng.choice(main)]
    if treats and chosen[0].family in MAIN_FAMILIES and rng.random() < p_combo:
        chosen.append(rng.choice(treats))

    roles = sorted({r for p in chosen for r in p.roles})
    has_nguoi = any("NGUOI" in p.slots for p in chosen)
    has_names = bool(roles) or has_nguoi
    n_people = len(roles) + (rng.randint(0, 3) if has_nguoi else 0)
    if has_nguoi:
        n_people = max(n_people, 2)
        if any(p.family in {"tru", "nhom"} for p in chosen):
            n_people = max(n_people, len(roles) + 1)  # someone outside the sharers / the excluded
    picked = rng.sample(names, n_people)
    role_names = dict(zip(roles, picked))
    table = picked if has_names else [f"Người {i + 1}" for i in range(rng.randint(2, 6))]

    drinks = [i for i, n in enumerate(items) if is_drink(n)]
    free_items = list(range(len(items)))
    parts, mentions, numbers = [], {}, []
    merged = Partial()
    for p in chosen:
        text, part, ms, nums = _fill_one(rng, p, role_names, table, free_items, items, joiners, drinks)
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
        assignments=[Assignment(item=i, people=pp, weights=ws) for i, (pp, ws) in sorted(merged.assignments.items())],
        default_people=default,
        treats=[Treat(**t) for t in merged.treats],
    )
    return Example(
        items=list(items),
        sentence=", ".join(parts),
        truth=truth,
        seed_ids=[p.id for p in chosen],
        families=[p.family for p in chosen],
        mentions=mentions,
        numbers=numbers,
    )
