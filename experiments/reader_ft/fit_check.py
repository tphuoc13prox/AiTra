"""Fit check for reader-ft (procedure step 3 of docs/experiments/reader-ft-plan.md). Diagnostic only.

Amendment 2026-12-10b: every run caps the CUDA caching allocator with
``torch.cuda.set_per_process_memory_fraction(4.50 GiB / total VRAM)`` before the model loads; the
fallback allocator setting is dropped (it spills into Windows shared memory).

For B = 1280, 1024, 768 (stop at the first that passes): 20 training steps (forward + backward +
optimiser step, batch 1) on the 20 training-pool images with the most image tokens at B, each with a
worst-case 768-token target.
Pass: no OOM, peak max_memory_reserved <= 4.50 GiB, and median s/step <= 1.3x the uncapped
default-allocator run of the same B on 2026-12-10 (<= 9.3 s at 1280, 7.5 s at 1024, 5.9 s at 768).
Then a 100-example timing run (random sample of the training pool, seed 1207, framing as in epoch 0)
estimates the run time; above config ``run_limit_hours`` the next smaller B is used (it must pass the
memory check too). If even B = 768 is too slow, it reports how many examples fit (amendment 2026-12-10).

    PYTHONPATH=src python experiments/reader_ft/fit_check.py

Writes results/reader-ft/fit-check.json. Each measurement runs in its own process so memory peaks
do not leak between them.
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
P_LIMIT_GIB = 4.50
# 1.3x the median s/step of the uncapped default-allocator runs of 2026-12-10 (7.17, 5.75, 4.56 s)
STEP_LIMIT_S = {1280: 9.3, 1024: 7.5, 768: 5.9}
N_MEM, N_TIME = 20, 100
GIB = 1024**3


def image_tokens(w: int, h: int, budget: int) -> int:
    from qwen_vl_utils import smart_resize

    hh, ww = smart_resize(h, w, factor=28, min_pixels=256 * 28 * 28, max_pixels=budget * 28 * 28)
    return hh * ww // (28 * 28)


def worst_target(tok, samples) -> list[int]:
    from aitra.reader.data import target_ids

    lens = sorted(((len(target_ids(tok, s.receipt)), s.id, s) for s in samples), key=lambda x: (-x[0], x[1]))
    a = target_ids(tok, lens[0][2].receipt)[:-1]
    b = target_ids(tok, lens[1][2].receipt)[:-1]
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    return (a + b)[:767] + [eos]


def child(mode: str, budget: int, out: Path) -> None:
    """One measurement in this process: mode 'mem' or 'time'."""
    import numpy as np
    import torch
    from PIL import Image

    import bitsandbytes as bnb
    from aitra.reader.config import load_config
    from aitra.reader.data import maybe_frame, open_image, training_example, training_pool
    from aitra.reader.model import (apply_memory_cap, load_base, load_processor, prepare_for_training,
                                    runtime_env, target_loss)
    from aitra.reader.prompt import load_instruction

    cfg = load_config()
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    instruction = load_instruction()
    processor = load_processor(budget)
    samples = training_pool(cfg["data"]["train"])
    res = {"mode": mode, "budget": budget, "env": runtime_env(),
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
    res["memory_cap"] = apply_memory_cap(cfg["memory_cap_gib"])
    model = prepare_for_training(load_base(quantized=True), cfg["lora"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.PagedAdamW8bit(params, lr=cfg["optimizer"]["lr"], weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats()
    for s, aug in batch:
        t0 = time.perf_counter()
        try:
            img = open_image(s.image_path)
            if aug:
                img, _ = maybe_frame(img, cfg["seed"], 0, s.id, s.noise_level)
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
    if res["steps"]:
        res["median_step_s"] = statistics.median(s["seconds"] for s in res["steps"])
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")


def run_child(mode: str, budget: int, tmp: Path) -> dict:
    out = tmp / f"{mode}-{budget}-capped.json"
    env = dict(os.environ)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", mode, "--budget", str(budget),
                        "--out", str(out)], env=env)
    if r.returncode != 0 or not out.exists():
        # a crash is a bug, not a memory result: stop instead of trying the next setting
        raise SystemExit(f"fit-check child {mode} B={budget} failed (exit {r.returncode}); see its log")
    return json.loads(out.read_text(encoding="utf-8"))


def mem_pass(r: dict) -> bool:
    return (r.get("oom") is False and r["peak_reserved_gib"] <= P_LIMIT_GIB
            and r["median_step_s"] <= STEP_LIMIT_S[r["budget"]])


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
    from aitra.reader.data import training_pool
    from aitra.reader.model import runtime_env

    cfg = load_config()
    if cfg["instruction_sha256"] is None:
        raise SystemExit("Phuoc's instruction sentence is missing")
    tmp = DATA_ROOT / "scratch" / "reader-ft-fit-capped"
    tmp.mkdir(parents=True, exist_ok=True)
    n_train = len(training_pool(cfg["data"]["train"]))
    limit_h = cfg["run_limit_hours"] / cfg["epochs"]
    runs, chosen, last_pass = [], None, None
    for b in BUDGETS:
        r = run_child("mem", b, tmp)
        r["pass"] = mem_pass(r)
        runs.append(r)
        print(f"mem B={b}: oom={r['oom']} reserved={r['peak_reserved_gib']:.3f} "
              f"allocated={r['peak_allocated_gib']:.3f} median_s={r.get('median_step_s', float('nan')):.2f} "
              f"pass={r['pass']}", flush=True)
        if not r["pass"]:
            continue
        t = run_child("time", b, tmp)
        runs.append(t)
        if t.get("oom") is not False:
            continue
        per_ex = statistics.mean(s["seconds"] for s in t["steps"][5:])  # skip warm-up steps
        t["seconds_per_example"] = per_ex
        t["epoch_hours_est"] = per_ex * n_train / 3600
        print(f"time B={b}: {per_ex:.2f} s/example, {per_ex * cfg['grad_accum']:.1f} s/optimiser step, "
              f"{t['epoch_hours_est']:.2f} h for {n_train} examples", flush=True)
        last_pass = {"budget": b, "epoch_hours_est": t["epoch_hours_est"], "seconds_per_example": per_ex,
                     "seconds_per_optimizer_step": per_ex * cfg["grad_accum"],
                     "peak_reserved_gib_worst_case": r["peak_reserved_gib"],
                     "peak_allocated_gib_worst_case": r["peak_allocated_gib"],
                     "median_step_s_worst_case": r["median_step_s"],
                     "peak_reserved_gib_timing": t["peak_reserved_gib"],
                     "memory_cap": r["memory_cap"], "n_train": n_train}
        if t["epoch_hours_est"] <= limit_h:
            chosen = last_pass
            break
    if chosen is None and last_pass is not None:
        # Amendment 2026-12-10: even the smallest passing B is too slow -> shrink the v1 part, then v2.
        n_fit = int(limit_h * 3600 / last_pass["seconds_per_example"])
        chosen = {**last_pass, "n_train_fit": n_fit,
                  "epoch_hours_est_fit": n_fit * last_pass["seconds_per_example"] / 3600,
                  "note": "no B met the time limit: reduce data.train to n_train_fit (v1 part first) by amendment"}
    result = {"experiment": "reader-ft", "step": "fit-check (capped, amendment 2026-12-10b)", "diagnostic": True,
              "rule": f"first B in {BUDGETS} with no OOM, peak reserved <= {P_LIMIT_GIB} GiB and median s/step <= "
                      f"{STEP_LIMIT_S} on the worst case under the memory cap, then estimated training time <= "
                      f"{cfg['run_limit_hours']} h over {n_train} examples x {cfg['epochs']} epoch(s)",
              "chosen": chosen, "runs": runs, "env": runtime_env(),
              "provenance": provenance({"fit_check": {"budgets": BUDGETS, "step_limit_s": STEP_LIMIT_S,
                                                      "n_mem": N_MEM, "n_time": N_TIME}, **cfg}, cfg["seed"])}
    out = RESULTS_DIR / "reader-ft" / "fit-check-capped.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(chosen), f"\nwrote {out}")


if __name__ == "__main__":
    main()
