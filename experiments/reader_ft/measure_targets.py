"""Procedure step 1 of reader-ft-plan.md: target lengths in the exact training format, and the dev gold file.

    PYTHONPATH=src python experiments/reader_ft/measure_targets.py

CPU only (tokenizer). Writes results/reader-ft/target-lengths.json and D:/AiTraData/reader/synthetic-v1-dev-gold.jsonl.
"""

from __future__ import annotations

import json
import statistics

from transformers import AutoTokenizer

from aitra.paths import RESULTS_DIR
from aitra.provenance import provenance
from aitra.reader.data import DEV_GOLD, load_split, target_ids, write_dev_gold
from aitra.reader.model import MODEL_ID, REVISION
from aitra.reader.prompt import MAX_TARGET_TOKENS, key_skeleton


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    out = {}
    for split in ("train", "dev"):
        lens = {s.id: len(target_ids(tok, s.receipt)) for s in load_split(split)}
        v = list(lens.values())
        out[split] = {"n": len(v), "median": statistics.median(v), "p90": q(v, 0.9), "p99": q(v, 0.99), "max": max(v),
                      "over_512": sum(x > 512 for x in v), "over_max_target": sum(x > MAX_TARGET_TOKENS for x in v),
                      "longest_ids": sorted(lens, key=lambda k: -lens[k])[:5]}
    n_gold = write_dev_gold()
    res = {"experiment": "reader-ft", "step": "target-lengths",
           "note": "token counts include the closing <|im_end|>; format = aitra.reader.prompt.format_target",
           "max_target_tokens": MAX_TARGET_TOKENS, "skeleton_tokens": len(tok(key_skeleton())["input_ids"]),
           "lengths": out, "dev_gold": {"path": str(DEV_GOLD), "n": n_gold},
           "provenance": provenance({"tokenizer": MODEL_ID, "revision": REVISION,
                                     "max_target_tokens": MAX_TARGET_TOKENS}, 1207)}
    path = RESULTS_DIR / "reader-ft" / "target-lengths.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("lengths", "skeleton_tokens", "dev_gold")}, indent=1))


if __name__ == "__main__":
    main()
