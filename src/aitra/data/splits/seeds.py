"""Phuoc's seed patterns: the only source of sentence wording for the synthetic split data.

File format (UTF-8, ``seed_patterns.tsv``; see docs/experiments/split-data-gen-plan.md):

    #joiners: , | + | với | và
    rieng	{A} {MON_A}, {B} {MON_B}, còn lại chia đều
    sl	{A} {SL_A} {MON}, {B} {SL_B}
    bao_nuoc	{A} bao nước

- Lines starting with ``#`` are comments, except ``#joiners:``, which lists the words used to
  join several names or items in one slot ("phở bò + trà đá", "Khôi với Nam").
- Each other line is ``family<TAB>pattern``. Slots are in braces, see ``SLOT_RE``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from aitra.data.splits.families import FAMILIES

SLOT_RE = re.compile(r"\{([A-Z_]+)\}")
ROLES = ("A", "B", "C", "D")
KNOWN_SLOTS = {*ROLES, "NGUOI", "N", "MON", *(f"MON_{r}" for r in ROLES), *(f"SL_{r}" for r in ROLES)}


class SeedError(ValueError):
    pass


@dataclass(frozen=True)
class SeedPattern:
    id: str  # "s07" = line order in the file
    family: str
    pattern: str

    @property
    def slots(self) -> list[str]:
        return SLOT_RE.findall(self.pattern)

    @property
    def roles(self) -> list[str]:
        """Person roles used anywhere in the pattern (as {A}, {MON_A} or {SL_A})."""
        used = set()
        for s in self.slots:
            r = s.split("_")[-1]
            if r in ROLES:
                used.add(r)
        return sorted(used)


def validate(p: SeedPattern) -> None:
    if p.family not in FAMILIES:
        raise SeedError(f"{p.id}: unknown family {p.family!r}; known: {sorted(FAMILIES)}")
    unknown = set(p.slots) - KNOWN_SLOTS
    if unknown:
        raise SeedError(f"{p.id}: unknown slots {sorted(unknown)}")
    for r in ROLES:
        if (f"MON_{r}" in p.slots or f"SL_{r}" in p.slots) and r not in p.slots:
            raise SeedError(f"{p.id}: {{MON_{r}}}/{{SL_{r}}} used without the name slot {{{r}}}")
    FAMILIES[p.family].check(p)


def parse_seeds(text: str) -> tuple[list[SeedPattern], list[str]]:
    patterns: list[SeedPattern] = []
    joiners: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue
        if line.lstrip().startswith("#"):
            body = line.lstrip()[1:].strip()
            if body.lower().startswith("joiners:"):
                joiners = [j.strip() for j in body.split(":", 1)[1].split("|") if j.strip()]
            continue
        if "\t" not in line:
            raise SeedError(f"line {lineno}: expected 'family<TAB>pattern'")
        family, pattern = (x.strip() for x in line.split("\t", 1))
        p = SeedPattern(id=f"s{len(patterns) + 1:02d}", family=family, pattern=pattern)
        validate(p)
        patterns.append(p)
    if not joiners:
        raise SeedError("missing '#joiners:' line")
    return patterns, joiners


def load_seeds(path: Path) -> tuple[list[SeedPattern], list[str]]:
    return parse_seeds(Path(path).read_text(encoding="utf-8-sig"))


def load_names(path: Path) -> list[str]:
    """One person name per line (Phuoc's list); blank lines and #comments ignored."""
    names = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and line not in names:
            names.append(line)
    return names
