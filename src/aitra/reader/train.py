"""Resumable QLoRA fine-tune of Qwen2-VL-2B on S2's synthetic receipts (reader-ft-plan.md).

    PYTHONPATH=src python -m aitra.reader.train --resume
    PYTHONPATH=src python -m aitra.reader.train --max-steps 3 --run-name smoke   # smoke test, scratch only

The same command resumes after any stop (Ctrl+C, crash, end of a session): it continues from the
newest checkpoint whose config hash matches and refuses any other. Checkpoints go to
D:/AiTraData/checkpoints/reader/<run-name>/step-N/ every ``checkpoint_every`` optimiser steps and at
each epoch end; checkpoints at the ``select_at`` steps are kept. The per-step log is appended to results/reader-ft/train-log.jsonl (scratch for smoke runs).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from aitra.paths import CHECKPOINTS_DIR, DATA_ROOT, RESULTS_DIR
from aitra.reader.config import load_config

GIB = 1024**3


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    order = list(range(n))
    random.Random(seed + epoch).shuffle(order)
    return order


def total_optimizer_steps(n_train: int, cfg: dict[str, Any]) -> int:
    return cfg["epochs"] * math.ceil(n_train / cfg["grad_accum"])


def select_steps(n_total: int, fractions: list[float]) -> set[int]:
    """Optimiser steps whose checkpoints are kept for selection (e.g. half-way and the end)."""
    return {max(1, math.ceil(f * n_total)) for f in fractions}


def run_config(cfg: dict[str, Any], n_train: int, n_dropped: int) -> dict[str, Any]:
    """What the config hash covers: frozen settings, the instruction hash and the data size."""
    keep = {k: v for k, v in cfg.items() if not k.endswith("_note")}
    keep["n_train_used"] = n_train
    keep["n_train_dropped_too_long"] = n_dropped
    return keep


# --------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------


def _rng_state() -> dict[str, Any]:
    import torch

    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def _set_rng_state(s: dict[str, Any]) -> None:
    import torch

    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])


def save_checkpoint(run_dir: Path, peft_model, opt, sched, state: dict[str, Any], keep_last: int) -> Path:
    import torch

    path = run_dir / f"step-{state['opt_step']:05d}"
    tmp = run_dir / f".tmp-step-{state['opt_step']:05d}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    peft_model.save_pretrained(str(tmp))
    torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "rng": _rng_state(), **state},
               tmp / "trainer_state.pt")
    (tmp / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)  # a checkpoint exists only once it is complete
    periodic = sorted(p for p in run_dir.glob("step-*") if not json.loads(
        (p / "state.json").read_text(encoding="utf-8")).get("keep"))
    for old in periodic[:-keep_last]:
        shutil.rmtree(old)
    return path


def latest_checkpoint(run_dir: Path, config_hash: str) -> Path | None:
    cands = []
    for p in run_dir.glob("step-*"):
        sf = p / "state.json"
        if sf.exists() and (p / "trainer_state.pt").exists():
            st = json.loads(sf.read_text(encoding="utf-8"))
            if st["config_hash"] != config_hash:
                raise SystemExit(f"{p} has config hash {st['config_hash'][:12]}, current {config_hash[:12]}: "
                                 "settings changed since this run started; refusing to resume (use a new --run-name)")
            cands.append((st["opt_step"], p))
    return max(cands)[1] if cands else None


def load_checkpoint(path: Path, peft_model, opt, sched) -> dict[str, Any]:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    set_peft_model_state_dict(peft_model, load_file(str(path / "adapter_model.safetensors"), device="cuda:0"))
    st = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(st["optimizer"])
    sched.load_state_dict(st["scheduler"])
    _set_rng_state(st["rng"])
    return {k: v for k, v in st.items() if k not in ("optimizer", "scheduler", "rng")}


# --------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="reader-ft")
    ap.add_argument("--resume", action="store_true", help="continue from the newest matching checkpoint")
    ap.add_argument("--max-steps", type=int, help="stop after this many optimiser steps (smoke tests)")
    args = ap.parse_args()

    cfg = load_config()
    if cfg["budget"] is None:
        raise SystemExit("config.json budget is null: run the fit check and write the amendment first")
    if cfg["instruction_sha256"] is None:
        raise SystemExit("Phuoc's instruction sentence (src/aitra/reader/instruction_vi.txt) is missing")
    if cfg.get("alloc_conf"):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = cfg["alloc_conf"]  # before the first CUDA allocation

    import torch
    from transformers import get_cosine_schedule_with_warmup

    import bitsandbytes as bnb
    from aitra.provenance import provenance
    from aitra.reader.data import TooLong, maybe_frame, open_image, target_ids, training_example, training_pool
    from aitra.reader.model import (apply_memory_cap, load_base, load_processor, prepare_for_training,
                                    runtime_env, target_loss)
    from aitra.reader.prompt import load_instruction

    smoke = args.max_steps is not None
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    instruction = load_instruction()
    processor = load_processor(cfg["budget"])
    tok = processor.tokenizer
    samples = training_pool(cfg["data"]["train"])
    tgts, used, dropped = {}, [], []
    for s in samples:
        t = target_ids(tok, s.receipt)
        (used if len(t) <= cfg["max_target_tokens"] else dropped).append(s)
        tgts[s.id] = t
    rcfg = run_config(cfg, len(used), len(dropped))
    prov0 = provenance(rcfg, seed)
    chash = prov0["config_hash"]

    run_dir = CHECKPOINTS_DIR / "reader" / args.run_name
    log_dir = (DATA_ROOT / "scratch" / "reader-ft") if smoke else (RESULTS_DIR / "reader-ft")
    log_path = log_dir / f"train-log-{args.run_name}.jsonl"
    log_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    memory_cap = apply_memory_cap(cfg["memory_cap_gib"])
    model = prepare_for_training(load_base(quantized=True), cfg["lora"])
    params = [p for p in model.parameters() if p.requires_grad]
    o = cfg["optimizer"]
    opt = bnb.optim.PagedAdamW8bit(params, lr=o["lr"], weight_decay=o["weight_decay"])
    n_total = total_optimizer_steps(len(used), cfg)
    sched = get_cosine_schedule_with_warmup(opt, o["warmup_steps"], n_total)
    keep_steps = select_steps(n_total, cfg["select_at"])

    state = {"epoch": 0, "pos": 0, "opt_step": 0, "config_hash": chash, "epoch_end": False, "keep": False}
    ckpt = latest_checkpoint(run_dir, chash)
    if ckpt is not None and not args.resume:
        raise SystemExit(f"{run_dir} already has checkpoints; pass --resume to continue, or use a new --run-name")
    if ckpt is not None:
        t0 = time.perf_counter()
        state = load_checkpoint(ckpt, model, opt, sched)
        state["epoch_end"] = state["keep"] = False
        print(f"resumed from {ckpt} (epoch {state['epoch']}, pos {state['pos']}, step {state['opt_step']}) "
              f"in {time.perf_counter() - t0:.1f}s", flush=True)
        if state["pos"] >= len(used):  # saved exactly at an epoch end
            state["epoch"], state["pos"] = state["epoch"] + 1, 0

    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "start", "time_utc": now(), "resumed_from": str(ckpt) if ckpt else None,
                            "state": state, "n_total_steps": n_total, "provenance": prov0,
                            "memory_cap": memory_cap, "env": runtime_env(),
                            "dropped_too_long": [s.id for s in dropped]}, ensure_ascii=False, default=str) + "\n")

    accum = cfg["grad_accum"]
    torch.cuda.reset_peak_memory_stats()
    steps_this_process = 0
    while state["epoch"] < cfg["epochs"]:
        order = epoch_order(len(used), seed, state["epoch"])
        while state["pos"] < len(used):
            t0 = time.perf_counter()
            batch = order[state["pos"]: state["pos"] + accum]
            losses, framed, n_img, n_tgt = [], 0, [], []
            for idx in batch:
                s = used[idx]
                img, fr = maybe_frame(open_image(s.image_path), seed, state["epoch"], s.id, s.noise_level)
                ex = training_example(processor, img, s.receipt, instruction, cfg["budget"], tgts[s.id])
                loss = target_loss(model, ex) / len(batch)
                loss.backward()
                losses.append(loss.item() * len(batch))
                framed += fr
                n_img.append(ex["image_tokens"])
                n_tgt.append(ex["target_tokens"])
            gnorm = torch.nn.utils.clip_grad_norm_(params, o["grad_clip"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            state["pos"] += len(batch)
            state["opt_step"] += 1
            steps_this_process += 1
            rec = {"step": state["opt_step"], "epoch": state["epoch"], "pos": state["pos"],
                   "loss": float(np.mean(losses)), "lr": sched.get_last_lr()[0], "grad_norm": float(gnorm),
                   "seconds": time.perf_counter() - t0, "framed": framed, "image_tokens_max": max(n_img),
                   "target_tokens_max": max(n_tgt),
                   "max_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
                   "max_allocated_gib": torch.cuda.max_memory_allocated() / GIB}
            epoch_end = state["pos"] >= len(used)
            keep = epoch_end or state["opt_step"] in keep_steps
            if keep or state["opt_step"] % cfg["checkpoint_every"] == 0:
                ts = time.perf_counter()
                state["epoch_end"], state["keep"] = epoch_end, keep
                p = save_checkpoint(run_dir, model, opt, sched, dict(state), cfg["keep_last"])
                state["epoch_end"] = state["keep"] = False
                rec["checkpoint"] = {"path": str(p), "seconds": time.perf_counter() - ts, "epoch_end": epoch_end,
                                     "keep": keep}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"step {rec['step']:4d}/{n_total} ep {state['epoch']} loss {rec['loss']:.4f} "
                  f"lr {rec['lr']:.2e} {rec['seconds']:.1f}s res {rec['max_reserved_gib']:.2f}G", flush=True)
            if smoke and steps_this_process >= args.max_steps:
                print("max-steps reached (smoke test)", flush=True)
                return
        state["epoch"], state["pos"] = state["epoch"] + 1, 0

    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "done", "time_utc": now(), "state": state}) + "\n")
    print("training done", flush=True)


if __name__ == "__main__":
    main()
