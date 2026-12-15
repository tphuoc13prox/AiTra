"""Failure breakdown of the OCR+regex baseline on synthetic dev (diagnostic, informational).

    PYTHONPATH=src python experiments/reader_ft/ocr_failures.py

For each dev set (v1, v2) and each S2 noise level, gold items are split by the loosest key they
match: strict; same money and name without diacritics (diacritic errors); same money, other name
error; no money match (amount or quantity wrong, or item missed). Writes
results/reader-ft/ocr-dev-failures.json.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

from aitra.eval.metrics import match_items, parse_receipt
from aitra.paths import RESULTS_DIR
from aitra.provenance import provenance
from aitra.reader.data import DATASETS, DEV_GOLDS, noise_levels

PRED = {"v1": Path("D:/AiTraData/reader/pred/ocr-dev"), "v2": Path("D:/AiTraData/reader/pred/ocr-dev-v2")}


def f1(tp, p, g):
    return 2 * tp / (p + g) if p + g else 0.0


def main() -> None:
    out = {}
    for v in ("v1", "v2"):
        levels = noise_levels(DATASETS[v])
        acc = collections.defaultdict(collections.Counter)
        for line in DEV_GOLDS[v].read_text(encoding="utf-8").splitlines():
            g = json.loads(line)
            gold = parse_receipt(g["receipt"])
            pf = PRED[v] / f"{g['id']}.json"
            pred = parse_receipt(json.loads(pf.read_text(encoding="utf-8"))) if pf.exists() else None
            items = pred.items if pred is not None else []
            for lv in ("all", levels.get(g["id"])):
                c = acc[lv]
                c["n"] += 1
                c["invalid"] += pred is None
                c["gold_items"] += len(gold.items)
                c["pred_items"] += len(items)
                for k in ("strict", "nodiac", "money"):
                    c[f"{k}_tp"] += match_items(items, gold.items, k)
                c["total_match"] += pred is not None and pred.total == gold.total
                c["count_match"] += len(items) == len(gold.items)
                c["merchant_match"] += pred is not None and (pred.merchant or None) == (gold.merchant or None)
        res = {}
        for lv, c in acc.items():
            gi = c["gold_items"]
            res[lv] = {"n": c["n"], "invalid": c["invalid"], "gold_items": gi, "pred_items": c["pred_items"],
                       "item_f1_strict": round(f1(c["strict_tp"], c["pred_items"], gi), 3),
                       "item_f1_money": round(f1(c["money_tp"], c["pred_items"], gi), 3),
                       "total_match_rate": round(c["total_match"] / c["n"], 3),
                       "item_count_match_rate": round(c["count_match"] / c["n"], 3),
                       "merchant_exact_rate": round(c["merchant_match"] / c["n"], 3),
                       "gold_items_by_error": {
                           "strict_match": round(c["strict_tp"] / gi, 3),
                           "diacritics_only": round((c["nodiac_tp"] - c["strict_tp"]) / gi, 3),
                           "other_name_error": round((c["money_tp"] - c["nodiac_tp"]) / gi, 3),
                           "money_wrong_or_missed": round((gi - c["money_tp"]) / gi, 3)}}
        out[v] = dict(sorted(res.items(), key=lambda kv: (kv[0] != "all", str(kv[0]))))
    r = {"experiment": "reader-ft", "step": "ocr-dev-failure-breakdown", "diagnostic": True,
         "note": "nodiac/money buckets use multiset matching per key, so the buckets are approximate when several items share a key",
         "results": out, "provenance": provenance({"pred": {k: str(p) for k, p in PRED.items()},
                                                   "gold": {k: str(p) for k, p in DEV_GOLDS.items()}}, 1207)}
    path = RESULTS_DIR / "reader-ft" / "ocr-dev-failures.json"
    path.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
