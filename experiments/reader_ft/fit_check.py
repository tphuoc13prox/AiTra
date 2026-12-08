"""Fit check for reader-ft (procedure step 3 of docs/experiments/reader-ft-plan.md). Diagnostic only.

For B = 1280, 1024, 768 (stop at the first that passes): 20 training steps (forward + backward +
optimiser step, batch 1) on the 20 training images with the most image tokens at B, each with a
worst-case 768-token target, first with the default allocator, then (if that fails) with
``garbage_collection_threshold:0.8,max_split_size_mb:128``.
Pass: no OOM and peak max_memory_reserved <= 4.50 GiB.
Then a 100-example timing run (random train sample, seed 1207, framing as in epoch 0) estimates
the epoch time; above 5.0 h per epoch the next smaller B is used (it must pass the memory check too).

    PYTHONPATH=src python experiments/reader_ft/fit_check.py

Writes results/reader-ft/fit-check.json. Each measurement runs in its own process so memory peaks
and allocator settings do not leak between them.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

BUDGETS = [1280, 1024, 768]
ALLOC_FALLBACK = "garbage_collection_threshold:0.8,max_split_size_mb:128"
P_LIMIT_GIB = 4.50
EPOCH_LIMIT_H = 5.0
N_MEM, N_TIME = 20, 100
GIB = 1024**3


def image_tokens(w: int, h: int, budget: int) -> int:
    from qwen_vl_utils import smart_resize

    hh, ww = smart_resize(h, w, factor=28, min_pixels=256 * 28 * 28, max_pixels=budget * 28 * 28)
    return hh * ww // (28 * 28)


def worst_target(tok, samples) -> list[int]:
    from aitra.reader.data import target_ids

    lens = sorted(((len(target_ids(tok, s.receipt)), s.id, s) for s in samples), key=lambda x: (-x[0], x[1]))
    a = target_ids(tok, lens[0][2])[:-1]
    b = target_ids(tok, lens[1][2])[:-1]
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    return (a + b)[:767] + [eos]


def child(mode: str, budget: int, out: Path) -> None:
    """One measurement in this process: mode 'mem' or 'time'."""
    import numpy as np
    import torch
    from PIL import Image

    import bitsandbytes as bnb
    from aitra.reader.config import load_config
    from aitra.reader.data import load_split, maybe_frame, open_image, training_example
    from aitra.reader.model import load_base, load_processor, prepare_for_training, target_loss
    from aitra.reader.prompt import load_instruction

    cfg = load_config()
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    instruction = load_instruction()
    processor = load_processor(budget)
    samples = load_split("train")
    res = {"mode": mode, "budget": budget, "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
           "torch_free_gib_before": torch.cuda.mem_get_info()[0] / GIB, "oom": False, "steps": []}
    if mode == "mem":
        sizes = {s.id: Image.open(s.image_path).size for s in samples}
        ranked = sorted(samples, key=lambda s: (-image_tokens(*sizes[s.id], budget), s.id))[:N_MEM]
        tgt = worst_target(processor.tokenizer, samples)
        batch = [(s, False) for s in ranked]
        res["ids"] = [s.id for s in ranked]
    else:
        batch = [(s, True) for s in random.Random(cfg["seed"]).sample(samples, N_TIME)]
        tgt = None
    model = prepare_for_training(load_base(quantized=True), cfg["lora"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.PagedAdamW8bit(params, lr=cfg["optimizer"]["lr"], weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats()
    for s, aug in batch:
        t0 = time.perf_counter()
        try:
            img = open_image(s.image_path)
            if aug:
                img, _ = maybe_frame(img, cfg["seed"], 0, s.id)
            ex = training_example(processor, img, s.receipt, instruction, budget, tgt)
            target_loss(model, ex).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        except torch.OutOfMemoryError as e:
            res["oom"], res["oom_message"] = True, str(e).splitlines()[0][:300]
            break
        res["steps"].append({"id": s.id, "seconds": time.perf_counter() - t0, "image_tokens": ex["image_tokens"],
                             "total_tokens": int(ex["input_ids"].shape[1]),
                             "max_reserved_gib": torch.cuda.max_memory_reserved() / GIB})
    res["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
    res["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / GIB
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")


def run_child(mode: str, budget: int, alloc: str | None, tmp: Path) -> dict:
    out = tmp / f"{mode}-{budget}-{'alloc' if alloc else 'default'}.json"
    env = dict(os.environ)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if alloc:
        env["PYTORCH_CUDA_ALLOC_CONF"] = alloc
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", mode, "--budget", str(budget),
                        "--out", str(out)], env=env)
    if r.returncode != 0 or not out.exists():
        return {"mode": mode, "budget": budget, "alloc_conf": alloc, "oom": None, "error": f"exit {r.returncode}"}
    return json.loads(out.read_text(encoding="utf-8"))


def mem_pass(r: dict) -> bool:
    return r.get("oom") is False and r["peak_reserved_gib"] <= P_LIMIT_GIB


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--child", choices=["mem", "time"])
    ap.add_argument("--budget", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.child:
        child(args.child, args.budget, args.out)
        return

    from aitra.paths import DATA_ROOT, RESULTS_DIR
    from aitra.provenance import provenance
    from aitra.reader.config import load_config

    cfg = load_config()
    if cfg["instruction_sha256"] is None:
        raise SystemExit("Phuoc's instruction sentence is missing (src/aitra/reader/instruction_vi.txt)")
    tmp = DATA_ROOT / "scratch" / "reader-ft-fit"
    tmp.mkdir(parents=True, exist_ok=True)
    runs, chosen = [], None
    for b in BUDGETS:
        r = run_child("mem", b, None, tmp)
        runs.append(r)
        alloc = None
        if not mem_pass(r):
            r = run_child("mem", b, ALLOC_FALLBACK, tmp)
            runs.append(r)
            alloc = ALLOC_FALLBACK
            if not mem_pass(r):
                continue
        t = run_child("time", b, alloc, tmp)
        runs.append(t)
        if t.get("oom") is not False:
            continue
        per_ex = statistics.mean(s["seconds"] for s in t["steps"][5:])  # skip warm-up steps
        t["epoch_hours_est"] = per_ex * 4001 / 3600
        if t["epoch_hours_est"] <= EPOCH_LIMIT_H:
            chosen = {"budget": b, "alloc_conf": alloc, "epoch_hours_est": t["epoch_hours_est"],
                      "peak_reserved_gib_worst_case": r["peak_reserved_gib"]}
            break
    result = {"experiment": "reader-ft", "step": "fit-check", "diagnostic": True,
              "rule": f"first B in {BUDGETS} with no OOM, peak reserved <= {P_LIMIT_GIB} GiB on the worst case, "
                      f"and estimated epoch <= {EPOCH_LIMIT_H} h",
              "chosen": chosen, "runs": runs,
              "provenance": provenance({"fit_check": {"budgets": BUDGETS, "alloc_fallback": ALLOC_FALLBACK,
                                                      "n_mem": N_MEM, "n_time": N_TIME}, **cfg}, cfg["seed"])}
    out = RESULTS_DIR / "reader-ft" / "fit-check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(chosen), f"\nwrote {out}")


if __name__ == "__main__":
    main()
