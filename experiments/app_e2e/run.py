"""The app with both real models on a few SYNTHETIC dev receipts: memory, load time, latency, fallbacks.

    PYTHONPATH=src python experiments/app_e2e/run.py --out results/app-e2e/<name>.json
    PYTHONPATH=src python experiments/app_e2e/run.py --dry          # stub reader + rules, no GPU

Requests go through the FastAPI app (``TestClient``), so upload, engine chain, fallback and the
by-rules flag are the ones a phone gets. Adapters are the app defaults (``FINAL_ADAPTER`` of each
module, or the AITRA_*_ADAPTER variables). This measures the integration; it is not an accuracy
result: 5 receipts and 5 sentences say nothing about quality. Never reads D:/AiTraData/real.

The failures are real ones: the CUDA cap is lowered to just above what is loaded (out of memory in
``generate``), and the parser may write only 4 tokens (invalid output).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

GIB = 1024**3
SEED = 1214
PICK = [("v1", "none"), ("v1", "light"), ("v2", "light"), ("v2", "heavy"), ("v2", "photo")]


class CardPeak(threading.Thread):
    """Peak memory of the whole card (nvidia-smi): includes the CUDA context, which torch does not count."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stop = 0, False

    @staticmethod
    def now() -> int:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        return int(out.split()[0])

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, self.now())
            time.sleep(0.5)


def pick_receipts() -> list:
    from aitra.reader.data import DATASETS, load_split

    rng, out = random.Random(SEED), []
    for ds, level in PICK:
        pool = [s for s in load_split("dev", DATASETS[ds]) if s.noise_level == level and len(s.receipt.items) >= 3]
        out.append(rng.choice(pool))
    return out


def sentence_for(receipt) -> tuple[str, list[tuple[int, list[str]]]]:
    """A demo sentence on the first two distinct dishes, and the assignment it means."""
    names = [i.name for i in receipt.items]
    a, b = [i for i, n in enumerate(names) if names.count(n) == 1][:2]
    return (f"Phước ăn {names[a].lower()}, Khôi và Nam ăn {names[b].lower()}, còn lại chia đều",
            [(a, ["Phước"]), (b, ["Khôi", "Nam"])])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dry", action="store_true", help="stub reader and rules parser, no GPU")
    ap.add_argument("--failures", action="store_true", help="only the failure steps")
    ap.add_argument("--budget-s", type=float, default=480, help="start no new step after this many seconds")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.environ["AITRA_READER"], os.environ["AITRA_PARSER"] = ("stub", "rules") if args.dry else ("vlm", "llm")

    from fastapi.testclient import TestClient

    from aitra.app.main import create_app
    from aitra.parser import infer as parser_infer
    from aitra.parser.ft_data import load_pairs
    from aitra.parser.model import other_gpu_python
    from aitra.provenance import provenance
    from aitra.reader import infer as reader_infer

    started = time.perf_counter()
    samples = pick_receipts()
    pairs = random.Random(SEED).sample(load_pairs("dev"), 5)
    cfg = {"engines": [os.environ["AITRA_READER"], os.environ["AITRA_PARSER"]],
           "adapters": {"reader": str(reader_infer.app_adapter()), "parser": str(parser_infer.app_adapter())},
           "receipts": [s.id for s in samples], "pairs": [p.id for p in pairs], "dry": args.dry}
    if not args.dry:
        if busy := other_gpu_python():
            raise SystemExit(f"GPU BUSY: {busy}")
        import torch
        card = CardPeak()
        cfg["card_mib_before"] = card.now()
        card.start()
    app = create_app()
    engines = app.state.engines
    client = TestClient(app)
    rows: list[dict] = []

    def step(name: str, call, **extra):
        if time.perf_counter() - started > args.budget_s:
            rows.append({"step": name, "skipped": "time budget"})
            return None
        if not args.dry and torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        r = call()
        row = {"step": name, "http": r.status_code, "wall_s": round(time.perf_counter() - t0, 2), **extra}
        body = r.json()
        for k in ("engine", "by_rules", "timings_ms", "detail", "review"):
            if body.get(k) is not None:
                row[k] = body[k]
        row["attempts"] = [{k: v for k, v in a.items() if v} for a in body.get("attempts", [])]
        if not args.dry and torch.cuda.is_initialized():
            row["gib"] = {"max_allocated": round(torch.cuda.max_memory_allocated() / GIB, 3),
                          "max_reserved": round(torch.cuda.max_memory_reserved() / GIB, 3),
                          "allocated_after": round(torch.cuda.memory_allocated() / GIB, 3)}
        row["loaded"] = engines.models.status()["loaded"]
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return body if r.status_code == 200 else None

    def read(s, name):
        return step(name, lambda: client.post("/api/read", files={"image": (s.image_path.name, s.image_path.read_bytes())}))

    def split(receipt, sentence, name):
        return step(name, lambda: client.post("/api/split", json={
            "receipt": receipt, "sentence": sentence, "accept_mismatch": True}))

    if not args.dry:  # the reader has no load() hook, so its load time is taken here
        t0 = time.perf_counter()
        reader_infer._READER = reader_infer.Reader(reader_infer.app_adapter())
        rows.append({"step": "load reader", "wall_s": round(time.perf_counter() - t0, 2)})
    for k, s in enumerate([] if args.failures else samples):
        body = read(s, f"read {k + 1} {s.id} {s.noise_level}")
        if body is None:
            continue
        got = body["receipt"]
        rows[-1]["items"] = len(got["items"])
        rows[-1]["amounts_right"] = ([i["amount"] for i in got["items"]] == [i.amount for i in s.receipt.items]
                                     and got["total"] == s.receipt.total)
        from aitra.schema import Receipt
        try:
            sentence, want = sentence_for(Receipt.model_validate(got))
        except ValueError:
            sentence, want = "Phước, Khôi, Nam chia đều", []
        out = split(got, sentence, f"split {k + 1} {s.id}")
        if out is not None:
            ins = out["instruction"]
            rows[-1]["sentence"] = sentence
            rows[-1]["as_meant"] = (sorted((a["item"], sorted(a["people"])) for a in ins["assignments"]) == want
                                    and sorted(ins["people"]) == ["Khôi", "Nam", "Phước"])

    for p in [] if args.failures else pairs:  # dev sentences with their own items; amounts are made up so the receipt adds up
        items = [{**i.model_dump(), "amount": 10000} for i in p.items]
        receipt = {"items": items, "subtotal": 10000 * len(items), "total": 10000 * len(items)}
        out = split(receipt, p.sentence, f"pair {p.id}")
        if out is not None:
            from aitra.schema import SplitInstruction
            rows[-1]["verified"] = parser_infer.verified(
                SplitInstruction.model_validate(out["instruction"]), p.truth, [i.quantity for i in p.items])

    if not args.dry:
        s0 = min(samples, key=lambda s: len(s.receipt.items))  # the shortest output, to keep the run short
        good = s0.receipt.model_dump(mode="json")
        sentence = sentence_for(s0.receipt)[0]
        total = torch.cuda.get_device_properties(0).total_memory

        def tight():
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + 8 * 1024**2) / total, 0)

        def normal():
            torch.cuda.set_per_process_memory_fraction(4.5 * GIB / total, 0)

        read(s0, "both loaded: read")
        split(good, sentence, "both loaded: split")
        tight()
        read(s0, "FAIL reader out of memory, both loaded")
        normal()
        split(good, sentence, "split after that")
        tight()
        split(good, sentence, "FAIL parser out of memory, both loaded")
        tight()
        split(good, sentence, "FAIL parser out of memory, alone")
        normal()
        parser_infer._PARSER.max_new, keep = 4, parser_infer._PARSER.max_new
        split(good, sentence, "FAIL parser output cut")
        parser_infer._PARSER.max_new = keep
        split(good, sentence, "split after that (2)")
        read(s0, "read, reader loads again")
        engines.models.unload("llm")
        tight()
        read(s0, "FAIL reader out of memory, alone")
        normal()
        t0 = time.perf_counter()
        engines.models.unload_all()
        rows.append({"step": "unload all", "wall_s": round(time.perf_counter() - t0, 2),
                     "gib": {"allocated_after": round(torch.cuda.memory_allocated() / GIB, 3),
                             "reserved_after": round(torch.cuda.memory_reserved() / GIB, 3)}})
        card.stop = True
        cfg["card_mib_peak"] = card.peak
    result = {"experiment": "app-e2e", "note": "integration check on synthetic dev data, not an accuracy result",
              "total_s": round(time.perf_counter() - started, 1), "rows": rows, "provenance": provenance(cfg, SEED)}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"total_s": result["total_s"], **cfg}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
