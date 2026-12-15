"""Checkpoint selection by teacher-forced dev loss (plan amendment 2026-12-11).

    PYTHONPATH=src python -m aitra.reader.select_loss --run-name reader-ft

For each kept checkpoint (the ``select_at`` steps, 599 and 1198), and for each dev set in
``config.json`` (v1 dev, v2 dev): the target-token cross-entropy of the gold JSON given the prompt and
the unframed dev image, with the same prompt, image budget, 4-bit load and memory cap as inference.
A set's loss is the sum of the CE over all its target tokens divided by their number (token-weighted
mean). A checkpoint's score is the unweighted mean of its two set losses. The lower score wins; a
difference below 0.001 goes to the later checkpoint.

Per-example losses are appended to D:/AiTraData/reader/selection-loss/step-N.jsonl, so a cut run
continues where it stopped. Writes results/reader-ft/selection-loss.json with provenance.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from aitra.paths import CHECKPOINTS_DIR, DATA_ROOT, RESULTS_DIR
from aitra.reader.config import load_config

TIE = 0.001
LOSS_DIR = DATA_ROOT / "reader" / "selection-loss"
OUT = RESULTS_DIR / "reader-ft" / "selection-loss.json"
# Coordinator hold (2026-12-11 evening, Phuoc: laptop quiet overnight). While this file exists the
# module exits at start with HELD_EXIT, before torch or CUDA is touched. Delete it to allow the run.
HOLD_FILE = DATA_ROOT / "scratch" / "HOLD_S1"
HELD_EXIT = 75


def held(hold_file: Path = HOLD_FILE) -> bool:
    """True when the hold file exists; prints one timestamped HELD line."""
    if not hold_file.exists():
        return False
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} HELD: {hold_file} exists; select_loss not started, "
          f"no GPU used; exit {HELD_EXIT}", flush=True)
    return True


def set_loss(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Token-weighted mean CE over one dev set from per-example {loss_sum, target_tokens} records."""
    tokens = sum(r["target_tokens"] for r in records)
    total = sum(r["loss_sum"] for r in records)
    return {"n": len(records), "target_tokens": tokens, "loss_sum": total, "loss": total / tokens}


def choose(scores: dict[int, float], tie: float = TIE) -> int:
    """Step with the lowest score; when the best two differ by less than ``tie``, the later step wins."""
    best = min(scores, key=lambda s: (scores[s], -s))
    close = [s for s in scores if scores[s] - scores[best] < tie]
    return max(close)


def read_done(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue  # a line cut by a hard stop
            if math.isfinite(r.get("loss_sum", float("nan"))):
                done[(r["dataset"], r["id"])] = r
    return done


def main() -> None:
    if held():
        raise SystemExit(HELD_EXIT)
    import torch

    from aitra.provenance import provenance
    from aitra.reader.data import DATASETS, load_split, open_image, target_ids, training_example
    from aitra.reader.model import apply_memory_cap, load_for_inference, load_processor, runtime_env, target_loss
    from aitra.reader.prompt import load_instruction
    from aitra.reader.train import select_steps, total_optimizer_steps

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="reader-ft")
    ap.add_argument("--steps", type=int, nargs="+", help="default: the select_at steps of the full run")
    args = ap.parse_args()

    cfg = load_config()
    instruction = load_instruction()
    processor = load_processor(cfg["budget"])
    tok = processor.tokenizer
    dev = {d["dataset"]: load_split(d["split"], DATASETS[d["dataset"]]) for d in cfg["data"]["dev"]}
    if args.steps:
        steps = sorted(args.steps)
    else:
        from aitra.reader.data import training_pool

        steps = sorted(select_steps(total_optimizer_steps(len(training_pool(cfg["data"]["train"])), cfg),
                                    cfg["select_at"]))
    run_dir = CHECKPOINTS_DIR / "reader" / args.run_name
    missing = [s for s in steps if not (run_dir / f"step-{s:05d}" / "adapter_config.json").exists()]
    if missing:
        raise SystemExit(f"checkpoints missing in {run_dir}: {missing}")
    memory_cap = apply_memory_cap(cfg["memory_cap_gib"])
    LOSS_DIR.mkdir(parents=True, exist_ok=True)

    per_step: dict[int, dict[str, Any]] = {}
    for step in steps:
        path = LOSS_DIR / f"{args.run_name}-step-{step:05d}.jsonl"
        done = read_done(path)
        todo = [(d, s) for d, ss in dev.items() for s in ss if (d, s.id) not in done]
        print(f"step {step}: {len(done)} kept, {len(todo)} to run", flush=True)
        if todo:
            model = load_for_inference(run_dir / f"step-{step:05d}")
            t0 = time.perf_counter()
            with path.open("a", encoding="utf-8") as f, torch.inference_mode():
                for k, (d, s) in enumerate(todo, 1):
                    tgt = target_ids(tok, s.receipt)
                    ex = training_example(processor, open_image(s.image_path), s.receipt, instruction,
                                          cfg["budget"], tgt)
                    loss = float(target_loss(model, ex))
                    r = {"dataset": d, "id": s.id, "target_tokens": len(tgt), "loss_sum": loss * len(tgt)}
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    done[(d, s.id)] = r
                    if k % 50 == 0 or k == len(todo):
                        print(f"  {k}/{len(todo)}  {(time.perf_counter() - t0) / k:.2f} s/example", flush=True)
            del model
            torch.cuda.empty_cache()
        sets = {d: set_loss([done[(d, s.id)] for s in ss]) for d, ss in dev.items()}
        per_step[step] = {"sets": sets, "score": sum(v["loss"] for v in sets.values()) / len(sets)}
        print(f"step {step}: " + ", ".join(f"{d} {v['loss']:.4f}" for d, v in sets.items())
              + f", score {per_step[step]['score']:.4f}", flush=True)

    selected = choose({s: v["score"] for s, v in per_step.items()})
    run_cfg = {"component": "reader-select-loss", "run_name": args.run_name, "steps": steps,
               "dev": cfg["data"]["dev"], "budget": cfg["budget"], "instruction_sha256": cfg["instruction_sha256"],
               "tie": TIE, "memory_cap": memory_cap, "env": runtime_env(),
               "adapters": {s: str(run_dir / f"step-{s:05d}") for s in steps}}
    out = {"provenance": provenance(run_cfg, cfg["seed"]), "per_step": per_step, "selected_step": selected,
           "selected_adapter": str(run_dir / f"step-{selected:05d}")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"selected step {selected}; wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
