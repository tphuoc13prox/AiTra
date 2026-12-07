"""Split families: what a seed pattern *means*. The ground truth is computed here, by code.

A seed pattern's family plus its filled slots fully determine the SplitInstruction, so every
generated sentence has a program-computed answer. Common to all families: a ``{MON_X}`` slot
means person X alone had those items. Family-specific meaning:

| family    | meaning                                                                     |
|-----------|-----------------------------------------------------------------------------|
| deu       | everything split equally among the table                                    |
| rieng     | only the {MON_X} ownership; everything else equal                           |
| con_lai   | {MON_X} ownership; the rest shared by the roles that have no {MON_X}        |
| sl        | {MON} split by quantity: counts {SL_X} cover the whole line (weights)       |
| sl_le     | role X took {SL_X} of {MON}; the rest of the line is shared (schema units)  |
| nhom      | {MON} shared equally by the roles that have no {MON_X}/{SL_X}               |
| bao       | {A} pays the whole bill                                                     |
| bao_mon   | {A} pays for {MON}                                                          |
| bao_nuoc  | {A} pays for every drink (the pattern itself says "nước"/"drink"/...)       |
| tra_phan  | {A} pays {B}'s whole share                                                  |
| tru       | {MON} shared by everyone except {A}                                         |

"The table" = every role in the pattern plus, when the pattern has {NGUOI}, 0–3 extra people.
Counts for ``sl``/``sl_le`` are chosen against the line's quantity by ``sample.py``, and turned
into weights or units by ``assignment_from_counts`` (the same policy as the parser and labels).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from aitra.parser.canonical import assignment_from_counts
from aitra.schema import Assignment

if TYPE_CHECKING:
    from aitra.data.splits.seeds import SeedPattern


@dataclass
class Fill:
    table: list[str]
    role_names: dict[str, str]  # "A" -> "Phước"
    mon: list[int] = field(default_factory=list)  # item indices for {MON}
    mon_role: dict[str, list[int]] = field(default_factory=dict)  # "A" -> indices for {MON_A}
    sl_role: dict[str, int] = field(default_factory=dict)  # "A" -> quantity for {SL_A}
    drinks: list[int] = field(default_factory=list)
    quantities: list[float] = field(default_factory=list)


@dataclass
class Partial:
    assignments: dict[int, Assignment] = field(default_factory=dict)
    default_people: list[str] | None = None
    treats: list[dict] = field(default_factory=list)  # Treat kwargs


@dataclass(frozen=True)
class Family:
    name: str
    needs: tuple[str, ...]  # slots that must appear
    build: Callable[[Fill, "SeedPattern"], Partial]
    extra_check: Callable[["SeedPattern"], str | None] = lambda p: None
    needs_drink: bool = False
    is_treat: bool = False

    def check(self, p: "SeedPattern") -> None:
        from aitra.data.splits.seeds import SeedError

        missing = [s for s in self.needs if s not in p.slots]
        if missing:
            raise SeedError(f"{p.id} ({self.name}): missing slots {missing}")
        msg = self.extra_check(p)
        if msg:
            raise SeedError(f"{p.id} ({self.name}): {msg}")


def _ownership(fill: Fill) -> Partial:
    part = Partial()
    for role, idxs in fill.mon_role.items():
        for i in idxs:
            part.assignments[i] = Assignment(item=i, people=[fill.role_names[role]])
    return part


def _owner_roles(p: "SeedPattern") -> set[str]:
    return {s[4:] for s in p.slots if s.startswith("MON_")}


def _sl_roles(p: "SeedPattern") -> set[str]:
    return {s[3:] for s in p.slots if s.startswith("SL_")}


def _free_roles(p: "SeedPattern") -> list[str]:
    return [r for r in p.roles if r not in _owner_roles(p) | _sl_roles(p)]


def _deu(fill: Fill, p) -> Partial:
    return _ownership(fill)


def _con_lai(fill: Fill, p) -> Partial:
    part = _ownership(fill)
    part.default_people = [fill.role_names[r] for r in _free_roles(p)]
    return part


def _sl(fill: Fill, p) -> Partial:
    """Used by sl and sl_le: the counts vs the line's quantity decide weights or units."""
    part = _ownership(fill)
    roles = sorted(fill.sl_role)
    for i in fill.mon:
        part.assignments[i] = assignment_from_counts(
            i, [fill.role_names[r] for r in roles], [float(fill.sl_role[r]) for r in roles], fill.quantities[i]
        )
    return part


def _nhom(fill: Fill, p) -> Partial:
    part = _ownership(fill)
    sharers = [fill.role_names[r] for r in _free_roles(p)]
    for i in fill.mon:
        part.assignments[i] = Assignment(item=i, people=sharers)
    return part


def _bao(fill: Fill, p) -> Partial:
    part = _ownership(fill)
    part.treats.append({"payer": fill.role_names["A"]})
    return part


def _bao_mon(fill: Fill, p) -> Partial:
    part = _ownership(fill)
    part.treats.append({"payer": fill.role_names["A"], "items": sorted(fill.mon)})
    return part


def _bao_nuoc(fill: Fill, p) -> Partial:
    part = _ownership(fill)
    part.treats.append({"payer": fill.role_names["A"], "items": sorted(fill.drinks)})
    return part


def _tra_phan(fill: Fill, p) -> Partial:
    part = _ownership(fill)
    part.treats.append({"payer": fill.role_names["A"], "covers": [fill.role_names["B"]]})
    return part


def _tru(fill: Fill, p) -> Partial:
    part = _ownership(fill)
    excluded = fill.role_names["A"]
    for i in fill.mon:
        part.assignments[i] = Assignment(item=i, people=[x for x in fill.table if x != excluded])
    return part


def _check_deu(p) -> str | None:
    if not ({"NGUOI", "N"} & set(p.slots) or len(p.roles) >= 2):
        return "needs {NGUOI}, {N} or at least two names"
    return None


def _check_rieng(p) -> str | None:
    return None if _owner_roles(p) else "needs at least one {MON_X}"


def _check_con_lai(p) -> str | None:
    if not _owner_roles(p):
        return "needs at least one {MON_X}"
    if not _free_roles(p):
        return "needs at least one name without {MON_X} (who shares the rest)"
    if "NGUOI" in p.slots:
        return "{NGUOI} is ambiguous here: name the people who share the rest"
    return None


def _check_sl(p) -> str | None:
    return None if len(_sl_roles(p)) >= 2 else "needs at least two {SL_X}"


def _check_sl_le(p) -> str | None:
    return None if _sl_roles(p) else "needs at least one {SL_X}"


def _check_nhom(p) -> str | None:
    if len(_free_roles(p)) < 2:
        return "needs at least two names without {MON_X} (who share {MON})"
    if "NGUOI" not in p.slots and not _owner_roles(p):
        return "needs {NGUOI} or another person with {MON_X}, else {MON} is shared by everyone"
    return None


def _check_tru(p) -> str | None:
    if "NGUOI" not in p.slots and len(p.roles) < 3:
        return "needs {NGUOI} or at least three names"
    return None


FAMILIES: dict[str, Family] = {
    f.name: f
    for f in [
        Family("deu", (), _deu, _check_deu),
        Family("rieng", (), _deu, _check_rieng),
        Family("con_lai", (), _con_lai, _check_con_lai),
        Family("sl", ("MON",), _sl, _check_sl),
        Family("sl_le", ("MON",), _sl, _check_sl_le),
        Family("nhom", ("MON",), _nhom, _check_nhom),
        Family("bao", ("A",), _bao, is_treat=True),
        Family("bao_mon", ("A", "MON"), _bao_mon, is_treat=True),
        Family("bao_nuoc", ("A",), _bao_nuoc, needs_drink=True, is_treat=True),
        Family("tra_phan", ("A", "B"), _tra_phan, is_treat=True),
        Family("tru", ("A", "MON"), _tru, _check_tru),
    ]
}
