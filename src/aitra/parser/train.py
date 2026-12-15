"""Resumable QLoRA fine-tune of the LLM split parser (parser-ft-plan.md).

    PYTHONPATH=src python -m aitra.parser.train --fit-check                  # step 1: micro-batch + timing
    PYTHONPATH=src python -m aitra.parser.train --run-name ft1 --resume      # step 3: FT-1
    PYTHONPATH=src python -m aitra.parser.train --run-name ft2 --stage ft2 --init-adapter <FT-1 dir> \
        --train-file <train2.jsonl> --resume                                 # step 7: FT-2
    PYTHONPATH=src python -m aitra.parser.train --run-name smoke --max-steps 3   # smoke test, scratch only

The same command resumes after any stop: it continues from the newest checkpoint whose config hash
matches and refuses any other. Checkpoints: D:/AiTraData/checkpoints/parser/<run-name>/step-N/ every
``checkpoint_every`` optimiser steps and at each epoch end. Every GPU job first checks nvidia-smi
and caps its CUDA memory at 4.50 GiB.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from aitra.parser.model import GIB, cuda_peak, cuda_sync, device, load_config
from aitra.paths import CHECKPOINTS_DIR, DATA_ROOT, RESULTS_DIR

RUNS_DIR = CHECKPOINTS_DIR / "parser"
RESULTS = RESULTS_DIR / "parser-ft"
STOPPED = 7  # exit code of a run that stopped because --stop-file appeared; the same command continues it


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    order = list(range(n))
    random.Random(seed + epoch).shuffle(order)
    return order


def total_optimizer_steps(n_train: int, epochs: int, effective_batch: int) -> int:
    return epochs * math.ceil(n_train / effective_batch)


def stage_settings(cfg: dict[str, Any], stage: str) -> dict[str, Any]:
    o = dict(cfg["optimizer"])
    epochs = cfg["epochs"]
    if stage == "ft2":
        epochs = cfg["ft2"]["epochs"]
        o.update(lr=cfg["ft2"]["lr"], warmup_steps=cfg["ft2"]["warmup_steps"])
    return {"epochs": epochs, "optimizer": o}


# --------------------------------------------------------------------------------------------
# Checkpoints (same design as the Gate 1 / reader-ft resume, verified on this machine)
# --------------------------------------------------------------------------------------------


def _rng_state() -> dict[str, Any]:
    import torch

    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(s: dict[str, Any]) -> None:
    import torch

    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_checkpoint(run_dir: Path, model, opt, sched, state: dict[str, Any], keep_last: int) -> Path:
    import torch

    path = run_dir / f"step-{state['opt_step']:05d}"
    tmp = run_dir / f".tmp-step-{state['opt_step']:05d}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(str(tmp))
    torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "rng": _rng_state(), **state},
               tmp / "trainer_state.pt")
    (tmp / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)  # a checkpoint exists only once it is complete
    periodic = sorted(p for p in run_dir.glob("step-*")
                      if not json.loads((p / "state.json").read_text(encoding="utf-8")).get("epoch_end"))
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


def load_checkpoint(path: Path, model, opt, sched) -> dict[str, Any]:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    set_peft_model_state_dict(model, load_file(str(path / "adapter_model.safetensors"), device=device()))
    st = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(st["optimizer"])
    sched.load_state_dict(st["scheduler"])
    _set_rng_state(st["rng"])
    return {k: v for k, v in st.items() if k not in ("optimizer", "scheduler", "rng")}


# --------------------------------------------------------------------------------------------
# Data and model
# --------------------------------------------------------------------------------------------


def load_train(tok, cfg, instruction: str, train_file: Path | None):
    from aitra.parser.ft_data import encode_all, load_pairs, pair_from_record

    if train_file is None:
        pairs = load_pairs("train")
    else:
        with train_file.open(encoding="utf-8") as f:
            pairs = [pair_from_record(json.loads(ln)) for ln in f if ln.strip()]
    return encode_all(tok, pairs, instruction, cfg["max_seq_len"])


def smoke_checks(tok, examples) -> None:
    """--cpu-smoke: on real tokens, every prompt ends in the empty think block (enable_thinking=False)
    and the unmasked labels decode to exactly a JSON object plus <|im_end|>."""
    from aitra.parser.ft_data import IGNORE
    from aitra.parser.llm_prompt import END

    for e in examples:
        b = next(i for i, x in enumerate(e.labels) if x != IGNORE)
        assert all(x == IGNORE for x in e.labels[:b]), e.id
        assert e.labels[b:] == e.input_ids[b:], e.id
        prompt = tok.decode(e.input_ids[:b])
        target = tok.decode(e.labels[b:])
        assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), (e.id, prompt[-80:])
        assert target.endswith(END), (e.id, target[-40:])
        json.loads(target[: -len(END)])
        print(f"smoke check {e.id}: {len(e.input_ids)} tokens, prompt {b}, target {len(e.input_ids) - b}; "
              f"template ends in the empty think block; labels decode to JSON + {END!r}", flush=True)


def build(cfg, init_adapter: Path | None, cpu_smoke: bool = False):
    """The model in training mode. from_pretrained returns eval mode, and PEFT leaves the base in it; HF then
    skips gradient checkpointing (and LoRA dropout) without an error (Amendment 2026-12-13)."""
    from aitra.parser.model import load_base, prepare_for_training

    base = load_base(cfg, cpu_smoke)
    if init_adapter is None:
        return prepare_for_training(base, cfg["lora"], kbit=not cpu_smoke).train()
    from peft import PeftModel, prepare_model_for_kbit_training

    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    return PeftModel.from_pretrained(base, str(init_adapter), is_trainable=True).train()


def train_step(model, examples, micro: int, pad_id: int, params, grad_clip: float,
               probe: dict[str, Any] | None = None):
    """One optimiser step over ``examples`` (the effective batch) in micro-batches of ``micro``.
    ``probe`` (fit check) receives the memory allocated after the first micro-batch's forward and backward."""
    import torch

    from aitra.parser.ft_data import collate
    from aitra.parser.model import target_loss

    n_micro = math.ceil(len(examples) / micro)
    total = 0.0
    for k in range(n_micro):
        chunk = examples[k * micro:(k + 1) * micro]
        ids, att, lab = (t.to(device()) for t in collate(chunk, pad_id))
        # weight each micro-batch by its share of examples, so the step loss is the mean over examples
        loss = target_loss(model, ids, att, lab) * (len(chunk) / len(examples))
        if probe is not None and k == 0:
            probe["allocated_after_forward_gib"] = torch.cuda.memory_allocated() / GIB
        loss.backward()
        if probe is not None and k == 0:
            probe["allocated_after_backward_gib"] = torch.cuda.memory_allocated() / GIB
        total += loss.item()
    gnorm = torch.nn.utils.clip_grad_norm_(params, grad_clip)
    return total, float(gnorm)


# --------------------------------------------------------------------------------------------
# Fit check (plan step 1)
# --------------------------------------------------------------------------------------------


def fit_check(cfg, tok, examples, guard: dict) -> dict[str, Any]:
    import torch
    from transformers import get_cosine_schedule_with_warmup

    import bitsandbytes as bnb

    longest = sorted(examples, key=lambda e: -len(e.input_ids))[:cfg["effective_batch"]]
    out: dict[str, Any] = {"guard": guard, "longest_tokens": [len(e.input_ids) for e in longest], "tries": []}
    chosen = None
    for micro in (16, 8, 4):
        before = torch.cuda.memory_allocated() / GIB  # ~0 unless an earlier try leaked
        model = build(cfg, None)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = bnb.optim.PagedAdamW8bit(params, lr=cfg["optimizer"]["lr"], weight_decay=0.0)
        sched = get_cosine_schedule_with_warmup(opt, 2, 20)
        torch.cuda.reset_peak_memory_stats()
        rec: dict[str, Any] = {"micro_batch": micro, "allocated_before_build_gib": before,
                               "allocated_after_build_gib": torch.cuda.memory_allocated() / GIB,
                               "training_mode": all(m.training for m in model.modules())}
        try:
            times = []
            for i in range(20):
                t0 = time.perf_counter()
                train_step(model, longest, micro, tok.pad_token_id, params, cfg["optimizer"]["grad_clip"],
                           rec if i == 0 else None)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            rec.update(oom=False, median_step_s=float(np.median(times[5:])))
        except torch.OutOfMemoryError as e:
            rec.update(oom=True, error=str(e)[:300])
        rec["max_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
        rec["max_allocated_gib"] = torch.cuda.max_memory_allocated() / GIB
        rec["pass"] = (not rec["oom"]) and rec["max_reserved_gib"] <= cfg["memory_cap_gib"]
        out["tries"].append(rec)
        del model, opt, sched, params
        gc.collect()  # the model sits in reference cycles; del alone leaves it on the card (Amendment 2026-12-13)
        torch.cuda.empty_cache()
        rec["allocated_after_cleanup_gib"] = torch.cuda.memory_allocated() / GIB
        if rec["pass"]:
            chosen = micro
            break
    out["chosen_micro_batch"] = chosen
    if chosen is not None:  # timing run: 100 random training examples, seed 1211
        model = build(cfg, None)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = bnb.optim.PagedAdamW8bit(params, lr=cfg["optimizer"]["lr"], weight_decay=0.0)
        sample = [examples[i] for i in random.Random(cfg["seed"]).sample(range(len(examples)), 96)]
        t0 = time.perf_counter()
        for k in range(0, len(sample), cfg["effective_batch"]):
            train_step(model, sample[k:k + cfg["effective_batch"]], chosen, tok.pad_token_id, params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        per_ex = (time.perf_counter() - t0) / len(sample)
        out["timing"] = {"examples": len(sample), "seconds_per_example": per_ex,
                         "epoch_hours_estimate": per_ex * len(examples) / 3600,
                         "max_reserved_gib": torch.cuda.max_memory_reserved() / GIB}
        out["pass"] = out["timing"]["epoch_hours_estimate"] <= 1.5
    else:
        out["pass"] = False
    return out


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="ft1")
    ap.add_argument("--stage", choices=["ft1", "ft2"], default="ft1")
    ap.add_argument("--init-adapter", type=Path, help="FT-2 starts from this adapter (FT-1's selected checkpoint)")
    ap.add_argument("--train-file", type=Path, help="FT-2 training pairs (train + judge-verified, capped)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fit-check", action="store_true")
    ap.add_argument("--log-dir", type=Path, help="folder of the training log (default results/parser-ft; keeps the tree clean)")
    ap.add_argument("--stop-file", type=Path, help="when this file appears: checkpoint after the current step, exit 7")
    ap.add_argument("--max-steps", type=int, help="stop after this many optimiser steps (smoke tests)")
    ap.add_argument("--cpu-smoke", action="store_true",
                    help="code-path test on the CPU (model.CPU_SMOKE): float32 without NF4, no cap or guard, plain "
                         "AdamW, the 4 longest train examples cut to 64 tokens around the prompt/target "
                         "boundary, 1 example per step, a checkpoint every step, scratch outputs only")
    ap.add_argument("--micro-batch", type=int, choices=[16, 8, 4],
                    help="the fit check's chosen micro-batch (Amendment 2026-12-11b); overrides ft_config")
    args = ap.parse_args(argv)
    if args.stage == "ft2" and not (args.init_adapter and args.train_file):
        raise SystemExit("--stage ft2 needs --init-adapter and --train-file")

    cfg = load_config()
    if args.micro_batch is not None:
        cfg["micro_batch"] = args.micro_batch  # covered by the config hash below
    from aitra.parser.llm_prompt import instruction_sha256, load_instruction
    from aitra.parser.model import gpu_guard, load_tokenizer

    instruction = load_instruction()  # refuses to start without Phuoc's sentence
    smoke_cpu = args.cpu_smoke
    if smoke_cpu:
        import torch as _t

        from aitra.parser.model import CPU_SMOKE

        _t.set_num_threads(CPU_SMOKE["threads"])
        # in-memory only: this cfg never goes back to ft_config.json, and the run dir is scratch
        cfg.update(effective_batch=CPU_SMOKE["batch"], micro_batch=CPU_SMOKE["batch"], checkpoint_every=1,
                   cpu_smoke=CPU_SMOKE)
        guard = {"cpu_smoke": True}
    else:
        guard = gpu_guard(cfg["memory_cap_gib"])

    import torch
    from transformers import get_cosine_schedule_with_warmup

    import bitsandbytes as bnb
    from aitra.provenance import provenance

    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tok = load_tokenizer(cfg)
    examples, dropped = load_train(tok, cfg, instruction, args.train_file)
    if smoke_cpu:
        examples = sorted(examples, key=lambda e: -len(e.input_ids))[:CPU_SMOKE["n_examples"]]
        smoke_checks(tok, examples)  # template and mask on the real, untruncated tokens
        from aitra.parser.ft_data import smoke_truncate

        examples = [smoke_truncate(e, CPU_SMOKE["truncate_to"], CPU_SMOKE["target_tokens_kept"]) for e in examples]

    if args.fit_check:
        res = fit_check(cfg, tok, examples, guard)
        res["provenance"] = provenance({**cfg, "instruction_sha256": instruction_sha256(), "mode": "fit-check",
                                        "n_train": len(examples), "dropped_too_long": dropped}, seed)
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "fit-check.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
        print(json.dumps({k: res[k] for k in ("chosen_micro_batch", "pass", "tries")}, indent=1, default=str))
        return

    micro = cfg["micro_batch"]
    if micro is None:
        raise SystemExit("ft_config.json micro_batch is null: run the fit check and write the amendment first")
    st = stage_settings(cfg, args.stage)
    rcfg = {**cfg, **st, "stage": args.stage, "instruction_sha256": instruction_sha256(),
            "n_train_used": len(examples), "n_train_dropped_too_long": len(dropped),
            "init_adapter": str(args.init_adapter) if args.init_adapter else None,
            "train_file": str(args.train_file) if args.train_file else "pairs_train.jsonl"}
    if args.train_file:  # rebuilt data must not continue an older run
        rcfg["train_sha256"] = hashlib.sha256(args.train_file.read_bytes()).hexdigest()
    prov0 = provenance(rcfg, seed)
    chash = prov0["config_hash"]

    smoke = args.max_steps is not None or smoke_cpu
    run_dir = (DATA_ROOT / "scratch" / "parser-ft-smoke" / args.run_name) if smoke_cpu else RUNS_DIR / args.run_name
    log_dir = args.log_dir or (DATA_ROOT / "scratch" / "parser-ft" if smoke else RESULTS)
    log_path = log_dir / f"train-log-{args.run_name}.jsonl"
    log_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    model = build(cfg, args.init_adapter, smoke_cpu)
    params = [p for p in model.parameters() if p.requires_grad]
    o = st["optimizer"]
    if smoke_cpu:  # paged 8-bit AdamW needs CUDA
        opt = torch.optim.AdamW(params, lr=o["lr"], weight_decay=o["weight_decay"])
    else:
        opt = bnb.optim.PagedAdamW8bit(params, lr=o["lr"], weight_decay=o["weight_decay"])
    eff = cfg["effective_batch"]
    n_total = total_optimizer_steps(len(examples), st["epochs"], eff)
    sched = get_cosine_schedule_with_warmup(opt, o["warmup_steps"], n_total)

    state = {"epoch": 0, "pos": 0, "opt_step": 0, "config_hash": chash, "epoch_end": False}
    ckpt = latest_checkpoint(run_dir, chash)
    if ckpt is not None and not args.resume:
        raise SystemExit(f"{run_dir} already has checkpoints; pass --resume to continue, or use a new --run-name")
    if ckpt is not None:
        state = load_checkpoint(ckpt, model, opt, sched)
        state["epoch_end"] = False
        print(f"resumed from {ckpt} (epoch {state['epoch']}, pos {state['pos']}, step {state['opt_step']})", flush=True)
        if state["pos"] >= len(examples):
            state["epoch"], state["pos"] = state["epoch"] + 1, 0

    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "start", "time_utc": now(), "resumed_from": str(ckpt) if ckpt else None,
                            "state": state, "n_total_steps": n_total, "guard": guard, "provenance": prov0,
                            "dropped_too_long": dropped}, ensure_ascii=False, default=str) + "\n")

    model.train()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    steps_this_process = 0
    while state["epoch"] < st["epochs"]:
        order = epoch_order(len(examples), seed, state["epoch"])
        while state["pos"] < len(examples):
            t0 = time.perf_counter()
            batch = [examples[i] for i in order[state["pos"]: state["pos"] + eff]]
            loss, gnorm = train_step(model, batch, micro, tok.pad_token_id, params, o["grad_clip"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            cuda_sync()
            state["pos"] += len(batch)
            state["opt_step"] += 1
            steps_this_process += 1
            rec = {"step": state["opt_step"], "epoch": state["epoch"], "pos": state["pos"], "loss": loss,
                   "lr": sched.get_last_lr()[0], "grad_norm": gnorm, "seconds": time.perf_counter() - t0,
                   "tokens_max": max(len(e.input_ids) for e in batch), **cuda_peak()}
            epoch_end = state["pos"] >= len(examples)
            stop = args.stop_file is not None and args.stop_file.exists()
            if epoch_end or stop or state["opt_step"] % cfg["checkpoint_every"] == 0:
                state["epoch_end"] = epoch_end
                p = save_checkpoint(run_dir, model, opt, sched, dict(state), cfg["keep_last"])
                state["epoch_end"] = False
                rec["checkpoint"] = {"path": str(p), "epoch_end": epoch_end}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"step {rec['step']:4d}/{n_total} ep {state['epoch']} loss {loss:.4f} lr {rec['lr']:.2e} "
                  f"{rec['seconds']:.1f}s res {rec['max_reserved_gib']}G", flush=True)
            if stop and state["opt_step"] < n_total:
                print(f"stopped on request after step {state['opt_step']}", flush=True)
                raise SystemExit(STOPPED)
            if smoke and steps_this_process >= args.max_steps:
                print("max-steps reached (smoke test)", flush=True)
                return
        state["epoch"], state["pos"] = state["epoch"] + 1, 0

    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "done", "time_utc": now(), "state": state}) + "\n")
    print("training done", flush=True)


if __name__ == "__main__":
    main()
