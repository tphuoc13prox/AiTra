"""Batched-inference check (plan amendment 2026-12-11): batch 1 vs batch B on the same images.

    PYTHONPATH=src python experiments/reader_ft/batch_check.py --data v1 --n 10 --batch-sizes 4 8

Runs zero-shot (or --adapter) on the first N dev images at batch 1, then at each batch size, under the
same 4.50 GiB memory cap. Reports per batch size: exact raw-text match with batch 1, same parsed Receipt,
s/image, and peak reserved memory. Writes results/reader-ft/batch-check.json with provenance.
Speed only: no prediction from this script is scored.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from aitra.provenance import provenance
from aitra.reader.config import load_config
from aitra.reader.data import DATASETS, load_split, open_image
from aitra.reader.infer import Reader
from aitra.reader.model import GIB, runtime_env

OUT = Path(__file__).resolve().parents[2] / "results" / "reader-ft" / "batch-check.json"


def run(reader: Reader, images, bs: int) -> tuple[list[str], float, float]:
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    raws: list[str] = []
    for k in range(0, len(images), bs):
        raws += [raw for _, raw, _ in reader.read_batch(images[k:k + bs])]
    wall = time.perf_counter() - t0
    return raws, wall / len(images), torch.cuda.max_memory_reserved() / GIB


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=["v1", "v2"], default="v1")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--adapter", default="none")
    args = ap.parse_args()

    adapter = None if args.adapter.lower() == "none" else Path(args.adapter)
    samples = load_split("dev", DATASETS[args.data])[: args.n]
    images = [open_image(s.image_path) for s in samples]
    reader = Reader(adapter)
    cfg = load_config()
    reader.read(images[0])  # warm-up, not timed

    from aitra.reader.prompt import extract_receipt

    base, base_s, base_mem = run(reader, images, 1)
    print(f"batch 1: {base_s:.1f} s/image, peak reserved {base_mem:.3f} GiB", flush=True)
    rows = [{"batch_size": 1, "s_per_image": round(base_s, 2), "peak_reserved_gib": round(base_mem, 3)}]
    base_parsed = [extract_receipt(r) for r in base]
    for bs in args.batch_sizes:
        try:
            raws, s, mem = run(reader, images, bs)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"batch {bs}: OOM under the cap", flush=True)
            rows.append({"batch_size": bs, "oom": True})
            continue
        same_raw = sum(a == b for a, b in zip(base, raws))
        same_parse = sum((p.model_dump() if p else None) == (q.model_dump() if q else None)
                         for p, q in zip(base_parsed, (extract_receipt(r) for r in raws)))
        rows.append({"batch_size": bs, "s_per_image": round(s, 2), "speedup": round(base_s / s, 2),
                     "peak_reserved_gib": round(mem, 3), "same_raw": same_raw, "same_receipt": same_parse,
                     "n": len(images)})
        print(f"batch {bs}: {s:.1f} s/image (x{base_s / s:.2f}), peak reserved {mem:.3f} GiB, "
              f"same raw {same_raw}/{len(images)}, same receipt {same_parse}/{len(images)}", flush=True)

    run_cfg = {"component": "reader-batch-check", "adapter": str(adapter) if adapter else None,
               "data": f"{args.data}/dev[:{args.n}]", "ids": [s.id for s in samples], "budget": reader.budget,
               "decoding": reader.decoding, "instruction_sha256": cfg["instruction_sha256"],
               "memory_cap": reader.memory_cap, "env": runtime_env(), "batch_sizes": args.batch_sizes}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"provenance": provenance(run_cfg, cfg["seed"]), "rows": rows},
                              ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
