"""End-to-end smoke run with the configured engines (same chains and fallbacks as the app).

    PYTHONPATH=src python -m aitra.app.smoke <image> "<sentence>"
    PYTHONPATH=src python -m aitra.app.smoke --demo lau "Phước, Khôi, Nam chia đều"
    AITRA_READER=ocr PYTHONPATH=src python -m aitra.app.smoke bill.jpg "Phước, Khôi chia đều" --json

Prints the receipt, the consistency check, the split instruction, the per-person amounts, which
engine answered each step and the latency per step. Exit code 0 on success, 2 if the receipt or
the sentence could not be handled.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from aitra.app import pipeline
from aitra.app.interfaces import ParseError, ReadError, engines_from_env
from aitra.app.stubs import DEMO_RECEIPTS
from aitra.calc import SplitError, split
from aitra.check import check


def _vnd(n: float) -> str:
    return f"{n:,.0f}".replace(",", ".") + " ₫"


def _attempts(atts: list[pipeline.Attempt]) -> str:
    parts = []
    for a in atts:
        s = f"{a.engine} {'ok' if a.ok else 'failed'} {a.load_ms + a.run_ms:.0f} ms"
        if a.load_ms:
            s += f" (load {a.load_ms:.0f})"
        if a.unloaded:
            s += f" [unloaded {', '.join(a.unloaded)}]"
        if a.error:
            s += f": {a.error}"
        parts.append(s)
    return " -> ".join(parts)


def run(image: Path | None, sentence: str, demo: str | None = None, as_json: bool = False) -> int:
    engines = engines_from_env()
    out = sys.stdout
    timings: dict[str, float] = {}
    if demo is not None:
        receipt, read_engine, read_atts = DEMO_RECEIPTS[demo][1], f"demo:{demo}", []
    else:
        try:
            r = pipeline.read(engines, image)  # type: ignore[arg-type]
        except ReadError as e:
            print(f"READ FAILED: {e}", file=sys.stderr)
            return 2
        receipt, read_engine, read_atts = r.receipt, r.engine, r.attempts
        timings["read"], timings["load_reader"] = r.total_ms, r.load_ms
    t0 = time.perf_counter()
    c = check(receipt)
    timings["check"] = round((time.perf_counter() - t0) * 1000, 1)
    try:
        p = pipeline.parse(engines, sentence, receipt)
    except ParseError as e:
        print(f"PARSE FAILED: {e}", file=sys.stderr)
        return 2
    timings["parse"], timings["load_parser"] = p.total_ms, p.load_ms
    t0 = time.perf_counter()
    try:
        result = split(receipt, p.instruction)
    except SplitError as e:
        print(f"SPLIT FAILED: {e}", file=sys.stderr)
        return 2
    timings["calc"] = round((time.perf_counter() - t0) * 1000, 1)

    if as_json:
        json.dump({"receipt": receipt.model_dump(mode="json"), "check": c.model_dump(mode="json"),
                   "review": pipeline.review(c), "instruction": p.instruction.model_dump(mode="json"),
                   "result": result.model_dump(mode="json"),
                   "engines": {"reader": read_engine, "parser": p.engine},
                   "attempts": {"reader": [a.model_dump() for a in read_atts],
                                "parser": [a.model_dump() for a in p.attempts]},
                   "timings_ms": timings}, out, ensure_ascii=False, indent=2)
        out.write("\n")
        return 0

    w = max([len(i.name) for i in receipt.items] + [12])
    print(f"== Receipt ({read_engine}) {receipt.merchant or ''}".rstrip())
    for i, it in enumerate(receipt.items):
        print(f"  {i:>2}. {it.name:<{w}} x{it.quantity:g} {_vnd(it.amount):>12}")
    for label, v in [("subtotal", receipt.subtotal), ("discount", receipt.discount),
                     ("service_fee", receipt.service_fee), ("vat", receipt.vat), ("total", receipt.total)]:
        if v:
            print(f"      {label:<{w}}    {_vnd(v):>12}")
    if receipt.vat_included:
        print("      (VAT included in prices)")
    print(f"== Check: {'ok' if c.ok else 'NOT consistent'} ({pipeline.review(c)})")
    if not c.ok and c.suspects:
        s = c.suspects[0]
        print(f"  top suspect: {s.field}{'' if s.index is None else f'[{s.index}]'} {s.current} -> {s.suggested} ({s.reason})")
    print(f"== Instruction ({p.engine})")
    print("  " + p.instruction.model_dump_json(exclude_none=True))
    print("== Per person")
    for s in result.shares:
        print(f"  {s.person:<12} {_vnd(s.amount):>12}")
    print(f"  {'total':<12} {_vnd(sum(s.amount for s in result.shares)):>12}  (printed {_vnd(result.total)})")
    print("== Engines")
    if read_atts:
        print(f"  reader: {_attempts(read_atts)}")
    print(f"  parser: {_attempts(p.attempts)}")
    print("== Latency (ms): " + ", ".join(f"{k} {v:g}" for k, v in timings.items()))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", type=Path, help="receipt photo")
    ap.add_argument("sentence", help="who pays what, in Vietnamese")
    ap.add_argument("--demo", choices=sorted(DEMO_RECEIPTS), help="use a demo bill instead of a photo")
    ap.add_argument("--json", action="store_true", help="print one JSON object")
    args = ap.parse_args(argv)
    if (args.image is None) == (args.demo is None):
        ap.error("give an image or --demo, not both")
    if args.image is not None and not args.image.is_file():
        ap.error(f"no such image: {args.image}")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    return run(args.image, args.sentence, args.demo, args.json)


if __name__ == "__main__":
    sys.exit(main())
