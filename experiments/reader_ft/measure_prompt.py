"""Prompt + target length with Phuoc's frozen instruction (CPU only, no model output).

    PYTHONPATH=src python experiments/reader_ft/measure_prompt.py

Counts the text tokens of the prompt (chat template + instruction + key skeleton, image pads excluded),
then for every training-pool and dev example the full sequence length (image tokens at each B + prompt
text tokens + target tokens incl. <|im_end|>), and how many exceed the limits. Writes
results/reader-ft/prompt-lengths.json.
"""

from __future__ import annotations

import json
import statistics

from PIL import Image
from qwen_vl_utils import smart_resize

from aitra.paths import RESULTS_DIR
from aitra.provenance import provenance
from aitra.reader.config import load_config
from aitra.reader.data import DATASETS, MIN_PIXELS, load_split, prompt_inputs, target_ids, training_pool
from aitra.reader.model import load_processor
from aitra.reader.prompt import MAX_TARGET_TOKENS, load_instruction

BUDGETS = [1280, 1024, 768]


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def main() -> None:
    cfg = load_config()
    instruction = load_instruction()
    proc = load_processor(768)
    tok = proc.tokenizer
    enc = prompt_inputs(proc, Image.new("RGB", (448, 448), "white"), instruction, 768)
    img_tok = int(enc["image_grid_thw"].prod(-1).sum().item() // 4)
    prompt_text_tokens = int(enc["input_ids"].shape[1]) - img_tok
    sets = {"train_pool": training_pool(cfg["data"]["train"]),
            "v1_dev": load_split("dev", DATASETS["v1"]), "v2_dev": load_split("dev", DATASETS["v2"])}
    out = {}
    for name, samples in sets.items():
        tl = [len(target_ids(tok, s.receipt)) for s in samples]
        sizes = [Image.open(s.image_path).size for s in samples]
        per_b = {}
        for b in BUDGETS:
            it = []
            for w, h in sizes:
                hh, ww = smart_resize(h, w, factor=28, min_pixels=MIN_PIXELS, max_pixels=b * 28 * 28)
                it.append(hh * ww // (28 * 28))
            tot = [i + prompt_text_tokens + t for i, t in zip(it, tl)]
            limit = b + prompt_text_tokens + MAX_TARGET_TOKENS
            per_b[str(b)] = {"seq_median": statistics.median(tot), "seq_p99": q(tot, 0.99), "seq_max": max(tot),
                             "seq_limit": limit, "over_seq_limit": sum(x > limit for x in tot)}
        out[name] = {"n": len(samples), "target_median": statistics.median(tl), "target_p99": q(tl, 0.99),
                     "target_max": max(tl), "over_max_target": sum(x > MAX_TARGET_TOKENS for x in tl),
                     "sequence": per_b}
    res = {"experiment": "reader-ft", "step": "prompt-lengths", "diagnostic": True,
           "instruction_sha256": cfg["instruction_sha256"], "prompt_text_tokens": prompt_text_tokens,
           "note": "prompt_text_tokens = chat template + instruction + key skeleton, without image pad tokens; "
                   "targets include <|im_end|>; limit per B = B + prompt_text_tokens + max_target_tokens",
           "max_target_tokens": MAX_TARGET_TOKENS, "sets": out,
           "provenance": provenance({"budgets": BUDGETS, **cfg}, cfg["seed"])}
    path = RESULTS_DIR / "reader-ft" / "prompt-lengths.json"
    path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("prompt_text_tokens", "sets")}, indent=1))


if __name__ == "__main__":
    main()
