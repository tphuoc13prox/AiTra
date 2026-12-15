"""Facts about S2's synthetic v2 for the reader-ft training-data amendment (CPU only, no model output).

    PYTHONPATH=src python experiments/reader_ft/measure_v2.py

Per split: noise-level counts, image sizes, image tokens at each candidate budget B, target lengths in
the exact training format. Also writes the v2 dev gold file for S5's runner.
Writes results/reader-ft/v2-data.json and D:/AiTraData/reader/synthetic-v2-dev-gold.jsonl.
"""

from __future__ import annotations

import collections
import json
import statistics

from PIL import Image
from qwen_vl_utils import smart_resize
from transformers import AutoTokenizer

from aitra.paths import RESULTS_DIR
from aitra.provenance import provenance
from aitra.reader.data import DEV_GOLD_V2, MIN_PIXELS, SYN_V2, load_split, target_ids, write_dev_gold
from aitra.reader.model import MODEL_ID, REVISION
from aitra.reader.prompt import MAX_TARGET_TOKENS

BUDGETS = [1280, 1024, 768]


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def dist(v):
    return {"median": statistics.median(v), "p10": q(v, 0.1), "p90": q(v, 0.9), "p99": q(v, 0.99),
            "min": min(v), "max": max(v)}


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    out = {}
    for split in ("train", "dev"):
        samples = load_split(split, SYN_V2)
        sizes = {s.id: Image.open(s.image_path).size for s in samples}
        tl = {s.id: len(target_ids(tok, s.receipt)) for s in samples}
        tokens = {}
        for b in BUDGETS:
            t = []
            for w, h in sizes.values():
                hh, ww = smart_resize(h, w, factor=28, min_pixels=MIN_PIXELS, max_pixels=b * 28 * 28)
                t.append(hh * ww // (28 * 28))
            tokens[str(b)] = dist(t)
        out[split] = {
            "n": len(samples),
            "noise_levels": dict(collections.Counter(s.noise_level for s in samples)),
            "width": dist([w for w, _ in sizes.values()]), "height": dist([h for _, h in sizes.values()]),
            "image_tokens": tokens,
            "target_tokens": {**dist(list(tl.values())), "over_512": sum(x > 512 for x in tl.values()),
                              "over_max_target": sum(x > MAX_TARGET_TOKENS for x in tl.values())},
            "merchant_null": sum(s.receipt.merchant is None for s in samples),
        }
    n_gold = write_dev_gold(DEV_GOLD_V2, SYN_V2)
    manifest = json.loads((SYN_V2 / "manifest.json").read_text(encoding="utf-8"))
    res = {"experiment": "reader-ft", "step": "v2-data-facts", "diagnostic": True,
           "data": str(SYN_V2), "s2_manifest": {k: manifest.get(k) for k in ("version", "count", "seed", "provenance")},
           "splits": out, "dev_gold": {"path": str(DEV_GOLD_V2), "n": n_gold},
           "provenance": provenance({"tokenizer": MODEL_ID, "revision": REVISION, "budgets": BUDGETS,
                                     "max_target_tokens": MAX_TARGET_TOKENS}, 1207)}
    path = RESULTS_DIR / "reader-ft" / "v2-data.json"
    path.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("splits", "dev_gold")}, indent=1, default=str))


if __name__ == "__main__":
    main()
