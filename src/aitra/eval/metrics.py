"""Per-unit scoring rules from ADR-0003 section 7.

Each ``score_*`` function scores one unit (receipt, sentence, bill) and returns plain numbers, so the
runner can stack them into arrays for the bootstrap. Corpus-level metrics are computed from those
arrays in ``aitra.eval.bootstrap`` (micro F1, rates, means).
"""

from __future__ import annotations

import re
from collections import Counter
from itertools import permutations
from typing import Any, Callable, Hashable, Sequence

from pydantic import ValidationError

from aitra.eval.normalize import norm_name, norm_name_nodiac, norm_person
from aitra.schema import LineItem, Receipt, SplitInstruction

QTY_TOL = 1e-6
WITHIN_VND = 1000

# --------------------------------------------------------------------------------------------
# Parsing predictions
# --------------------------------------------------------------------------------------------


def _unwrap(obj: Any, key: str) -> Any:
    """Accept a bare object, a label record ({"receipt": ...}), {"prediction": ...} or {"raw": "<json>"}."""
    import json

    if isinstance(obj, str):
        obj = json.loads(obj)
    if isinstance(obj, dict):
        if key in obj and isinstance(obj[key], (dict, str)):
            return _unwrap(obj[key], key)
        if "prediction" in obj:
            return _unwrap(obj["prediction"], key)
        if "raw" in obj and isinstance(obj["raw"], str):
            return _unwrap(obj["raw"], key)
    return obj


def parse_receipt(obj: Any) -> Receipt | None:
    """Return a valid Receipt or None (missing, not JSON, or fails validation)."""
    if obj is None:
        return None
    try:
        return Receipt.model_validate(_unwrap(obj, "receipt"))
    except (ValidationError, ValueError, TypeError):
        return None


def parse_split(obj: Any) -> SplitInstruction | None:
    if obj is None:
        return None
    try:
        return SplitInstruction.model_validate(_unwrap(obj, "split"))
    except (ValidationError, ValueError, TypeError):
        return None


# --------------------------------------------------------------------------------------------
# Reader: line items and total
# --------------------------------------------------------------------------------------------


def _qty(q: float) -> int:
    """Quantity key: equal within QTY_TOL. Rounding to micro-units makes the key hashable."""
    return round(q / QTY_TOL)


ITEM_KEYS: dict[str, Callable[[LineItem], Hashable]] = {
    "strict": lambda it: (norm_name(it.name), _qty(it.quantity), it.amount),
    "nodiac": lambda it: (norm_name_nodiac(it.name), _qty(it.quantity), it.amount),
    "money": lambda it: (_qty(it.quantity), it.amount),
    "name": lambda it: norm_name(it.name),
}
PRIMARY_ITEM_KEY = "strict"


def match_items(pred: list[LineItem], gold: list[LineItem], key: str = PRIMARY_ITEM_KEY) -> int:
    """Number of true positives: size of the multiset intersection of item keys."""
    f = ITEM_KEYS[key]
    return sum((Counter(map(f, pred)) & Counter(map(f, gold))).values())


def score_receipt(pred: Receipt | None, gold: Receipt) -> dict[str, float]:
    """Per-receipt counts. A failed prediction has zero items and misses the total."""
    items = pred.items if pred is not None else []
    out: dict[str, float] = {"parse_fail": float(pred is None)}
    for key in ITEM_KEYS:
        out[f"{key}_tp"] = match_items(items, gold.items, key)
        out[f"{key}_pred"] = len(items)
        out[f"{key}_gold"] = len(gold.items)
    out["total_match"] = float(pred is not None and pred.total == gold.total)

    # unit_price accuracy on strict-matched items whose gold unit price is printed
    up_ok = up_n = 0
    if pred is not None:
        f = ITEM_KEYS["strict"]
        pool: dict[Hashable, list[LineItem]] = {}
        for it in pred.items:
            pool.setdefault(f(it), []).append(it)
        for g in gold.items:
            cands = pool.get(f(g))
            if cands:
                p = cands.pop(0)
                if g.unit_price is not None:
                    up_n += 1
                    up_ok += int(p.unit_price == g.unit_price)
    out["unit_price_ok"] = up_ok
    out["unit_price_n"] = up_n
    return out


# --------------------------------------------------------------------------------------------
# Parser: canonical form and exact match
# --------------------------------------------------------------------------------------------


class NonCanonical(ValueError):
    """The instruction cannot be resolved (index out of range, duplicate item, units > quantity, ...)."""


SPEAKER = "tôi"  # output convention: the speaker ("tui", "mình", "tôi") is written "Tôi"
_ANON = re.compile(r"^(?:người|nguoi)\s*(\d+)$")  # output convention: unnamed head counts "Người 1..N"
UNITS_TOL = 1e-6
MAX_ANON_PERMUTATIONS = 8  # anonymous people are matched up to relabeling when there are at most 8


def canon_person(name: str) -> str:
    """P(name), with "Nguoi 3" / "người3" written as "người 3"."""
    key = norm_person(name)
    m = _ANON.match(key)
    return f"người {int(m.group(1))}" if m else key


def _is_anon(name: str) -> bool:
    return _ANON.match(name) is not None


def canonical_split(s: SplitInstruction, quantities: Sequence[float]) -> dict[str, Any]:
    """Resolve an instruction against the receipt lines into a comparable form (ADR-0003 section 7).

    ``quantities`` has one entry per receipt line: its printed quantity (1 when none is printed,
    the schema default; at Gate 3 the ``xN`` suffix, else 1). ``len(quantities)`` is the item count.
    """
    n_items = len(quantities)
    if any(q is None or q <= 0 for q in quantities):
        raise ValueError("every line needs a positive quantity (1 when none is printed)")
    people = frozenset(canon_person(p) for p in s.people)
    if s.default_people is not None and not s.default_people:
        raise NonCanonical("default_people is empty")
    default = [canon_person(p) for p in s.default_people] if s.default_people else sorted(people)

    by_item: dict[int, Any] = {}
    for a in s.assignments:
        if a.item >= n_items:
            raise NonCanonical(f"item index {a.item} >= {n_items}")
        if a.item in by_item:
            raise NonCanonical(f"two assignments for item {a.item}")
        by_item[a.item] = a

    def add(frac: dict[str, float], names: list[str], weights: list[float], part: float) -> None:
        total = float(sum(weights))
        for name, w in zip(names, weights):
            frac[name] = frac.get(name, 0.0) + part * w / total

    shares = []
    for i in range(n_items):
        frac: dict[str, float] = {}
        a = by_item.get(i)
        if a is None:
            add(frac, default, [1.0] * len(default), 1.0)
        else:
            names = [canon_person(p) for p in a.people]
            if a.units is not None:
                used = float(sum(a.units))
                q = float(quantities[i])
                if used > q + UNITS_TOL:
                    raise NonCanonical(f"item {i}: units {used:g} > quantity {q:g}")
                add(frac, names, list(a.units), used / q)
                if q - used > UNITS_TOL:
                    add(frac, default, [1.0] * len(default), (q - used) / q)
            else:
                add(frac, names, a.weights or [1.0] * len(names), 1.0)
        shares.append(frozenset((k, round(v, 9)) for k, v in frac.items() if round(v, 9) > 0))

    treats: Counter = Counter()
    for t in s.treats:
        payer = canon_person(t.payer)
        covers = {canon_person(c) for c in t.covers} if t.covers is not None else set(people)
        covers.discard(payer)
        items = frozenset(t.items) if t.items is not None else frozenset(range(n_items))
        if any(i >= n_items for i in items):
            raise NonCanonical("treat refers to an item out of range")
        if covers and items:  # a treat that covers nobody else changes nothing
            treats[(payer, frozenset(covers), items)] += 1

    return {"people": people, "shares": tuple(shares), "treats": treats}


def _rename(c: dict[str, Any], m: dict[str, str]) -> dict[str, Any]:
    r = lambda n: m.get(n, n)  # noqa: E731
    return {
        "people": frozenset(map(r, c["people"])),
        "shares": tuple(frozenset((r(k), v) for k, v in sh) for sh in c["shares"]),
        "treats": Counter({(r(p), frozenset(map(r, cov)), it): k for (p, cov, it), k in c["treats"].items()}),
    }


def _compare(p: dict[str, Any], g: dict[str, Any]) -> dict[str, float]:
    return {
        "people_ok": float(p["people"] == g["people"]),
        "treats_ok": float(p["treats"] == g["treats"]),
        "items_ok": float(sum(a == b for a, b in zip(p["shares"], g["shares"]))),
        "exact": float(p["people"] == g["people"] and p["treats"] == g["treats"] and p["shares"] == g["shares"]),
    }


def score_split(pred: SplitInstruction | None, gold: SplitInstruction,
                quantities: Sequence[float]) -> dict[str, float]:
    """Per-sentence scores: exact match plus diagnostics.

    Anonymous people ("Người 1..N") are interchangeable: the prediction's anonymous labels are
    matched to the gold ones under the relabeling that scores best (exact first, then items).
    """
    g = canonical_split(gold, quantities)
    out = {"parse_fail": 1.0, "exact": 0.0, "people_ok": 0.0, "treats_ok": 0.0,
           "items_ok": 0.0, "items_n": float(len(quantities))}
    if pred is None:
        return out
    out["parse_fail"] = 0.0
    try:
        p = canonical_split(pred, quantities)
    except NonCanonical:
        return out
    best = _compare(p, g)
    pa = sorted(n for n in p["people"] if _is_anon(n))
    ga = sorted(n for n in g["people"] if _is_anon(n))
    if not best["exact"] and pa and len(pa) == len(ga) and len(pa) <= MAX_ANON_PERMUTATIONS:
        for perm in permutations(ga):
            cand = _compare(_rename(p, dict(zip(pa, perm))), g)
            if (cand["exact"], cand["items_ok"]) > (best["exact"], best["items_ok"]):
                best = cand
                if best["exact"]:
                    break
    out.update(best)
    return out


# --------------------------------------------------------------------------------------------
# End to end: per-person amounts
# --------------------------------------------------------------------------------------------


def parse_amounts(obj: Any) -> dict[str, int] | None:
    """Per-person rounded amounts from a SplitResult-like dict ({"shares": [...]}) or {"amounts": {...}}."""
    if not isinstance(obj, dict) or obj.get("error"):
        return None
    obj = obj.get("result", obj)
    if "amounts" in obj and isinstance(obj["amounts"], dict):
        raw = obj["amounts"].items()
    elif "shares" in obj:
        raw = ((s["person"], s["amount"]) for s in obj["shares"])
    else:
        return None
    out: dict[str, int] = {}
    for name, amount in raw:
        key = norm_person(str(name))
        out[key] = out.get(key, 0) + int(amount)
    return out


def score_bill(pred: dict[str, int] | None, gold: dict[str, int], within: int = WITHIN_VND) -> dict[str, float]:
    """Per-bill scores. Missing person: error = gold amount; extra person: error = predicted amount."""
    gold = {norm_person(k): v for k, v in gold.items()}
    failed = pred is None
    pred = {} if pred is None else {norm_person(k): v for k, v in pred.items()}
    errors = [abs(pred.get(k, 0) - gold.get(k, 0)) if (k in pred and k in gold)
              else (gold[k] if k in gold else pred[k])
              for k in sorted(set(gold) | set(pred))]
    same_people = set(pred) == set(gold)
    within_n = sum(1 for k in gold if k in pred and abs(pred[k] - gold[k]) <= within)
    return {
        "fail": float(failed),
        "bill_ok": float(not failed and same_people and all(e <= within for e in errors)),
        "abs_err_sum": float(sum(errors)),
        "persons_n": float(len(errors)),
        "persons_within": float(within_n),
        "gold_persons_n": float(len(gold)),
        "_errors": errors,  # per-person absolute errors, for the median (not bootstrapped)
    }
