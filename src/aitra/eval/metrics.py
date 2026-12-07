"""Per-unit scoring rules from ADR-0003 section 7.

Each ``score_*`` function scores one unit (receipt, sentence, bill) and returns plain numbers, so the
runner can stack them into arrays for the bootstrap. Corpus-level metrics are computed from those
arrays in ``aitra.eval.bootstrap`` (micro F1, rates, means).
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Hashable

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
    """The instruction cannot be resolved (index out of range, duplicate item)."""


def canonical_split(s: SplitInstruction, n_items: int) -> dict[str, Any]:
    """Resolve an instruction against ``n_items`` into a comparable form (ADR-0003 section 7)."""
    people = frozenset(norm_person(p) for p in s.people)
    default = [norm_person(p) for p in s.default_people] if s.default_people else sorted(people)

    by_item: dict[int, tuple[list[str], list[float] | None]] = {}
    for a in s.assignments:
        if a.item >= n_items:
            raise NonCanonical(f"item index {a.item} >= {n_items}")
        if a.item in by_item:
            raise NonCanonical(f"two assignments for item {a.item}")
        by_item[a.item] = ([norm_person(p) for p in a.people], a.weights)

    shares = []
    for i in range(n_items):
        names, weights = by_item.get(i, (default, None))
        w = weights if weights is not None else [1.0] * len(names)
        total = float(sum(w))
        frac: dict[str, float] = {}
        for name, wi in zip(names, w):
            frac[name] = frac.get(name, 0.0) + wi / total
        shares.append(frozenset((k, round(v, 9)) for k, v in frac.items()))

    treats = Counter()
    for t in s.treats:
        payer = norm_person(t.payer)
        covers = {norm_person(c) for c in t.covers} if t.covers is not None else set(people)
        covers.discard(payer)
        items = frozenset(t.items) if t.items is not None else frozenset(range(n_items))
        treats[(payer, frozenset(covers), items)] += 1

    return {"people": people, "shares": tuple(shares), "treats": treats}


def score_split(pred: SplitInstruction | None, gold: SplitInstruction, n_items: int) -> dict[str, float]:
    """Per-sentence scores: exact match plus diagnostics."""
    g = canonical_split(gold, n_items)
    out = {"parse_fail": 1.0, "exact": 0.0, "people_ok": 0.0, "treats_ok": 0.0,
           "items_ok": 0.0, "items_n": float(n_items)}
    if pred is None:
        return out
    out["parse_fail"] = 0.0
    try:
        p = canonical_split(pred, n_items)
    except NonCanonical:
        return out
    out["people_ok"] = float(p["people"] == g["people"])
    out["treats_ok"] = float(p["treats"] == g["treats"])
    out["items_ok"] = float(sum(a == b for a, b in zip(p["shares"], g["shares"])))
    out["exact"] = float(out["people_ok"] and out["treats_ok"] and p["shares"] == g["shares"])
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
