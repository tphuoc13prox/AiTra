"""End-to-end predictions: photo + sentence -> per-person amounts, through the app's own pipeline.

    python -m aitra.eval.e2e_predict --ids <pred>/ids.txt --images <real>/images --labels <real>/labels \
        --out <pred>/e2e.jsonl --warmup-root D:/AiTraData/synthetic/receipts/v1 [--resume]

The engines are the app's (``aitra.app.interfaces.engines_from_env``): ``AITRA_READER`` and ``AITRA_PARSER`` name the
chains, the keyword rules are always the parser's last fallback, and ``aitra.app.pipeline`` decides when an engine
hands over to the next. Then ``aitra.calc.split`` with its default rounding policy. No human correction.

From a label only ``image`` and ``sentence`` are read; its receipt, split and amounts are never used here.

One JSON line per bill, written as soon as the bill is done:
  {"id", "latency_s", "engines": {"reader", "parser"}, "review", "result": SplitResult}       on success
  {"id", "latency_s", "error": "read" | "parse" | "split", "message"}                             on failure
A failed bill counts as wrong when scored (``aitra.eval.metrics.parse_amounts``), and keeps its latency.

Latency (ADR-0003 section 7): wall-clock seconds from (image, sentence) to SplitResult, with the models already
loaded, after one warm-up bill on a synthetic image that is not recorded. Load time goes once into the meta file
``<out>.meta.json``, written when every id has a line.

Exit codes: 0 every bill written, 4 a chain's first model did not load (no bill run), 7 stopped as asked by ``--stop-file`` (the same command with ``--resume``
continues). Prints counts only: never a sentence, an amount, a name or how many bills failed (that is a metric).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

WARMUP_SENTENCE = "Phước, Khôi chia đều"
SEED = 20261213


def read_ids(path: Path) -> list[str]:
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def done_ids(out: Path) -> set[str]:
    """Ids with a complete line in ``out``. A torn last line (killed mid-write) is dropped from the file."""
    if not out.is_file():
        return set()
    keep, ids = [], set()
    for line in out.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and "id" in rec and "latency_s" in rec:
            keep.append(line)
            ids.add(rec["id"])
    out.write_text("".join(x + "\n" for x in keep), encoding="utf-8")
    return ids


def bill_inputs(labels: Path, images: Path, i: str) -> tuple[Path, str]:
    from aitra.eval.labels import LabelRecord

    lab = LabelRecord.model_validate_json((labels / f"{i}.json").read_text(encoding="utf-8"))
    if lab.exclude or not lab.sentence or lab.split is None:
        raise SystemExit(f"{i}: not an end-to-end bill (excluded, or no sentence or split)")
    return images / lab.image, lab.sentence


def run_bill(engines: Any, image: Path, sentence: str) -> dict[str, Any]:
    from aitra.app import pipeline
    from aitra.app.interfaces import ParseError, ReadError
    from aitra.calc import SplitError, split
    from aitra.check import check

    t0 = time.perf_counter()
    rec: dict[str, Any] = {}
    try:
        r = pipeline.read(engines, image)
    except ReadError as e:
        rec = {"error": "read", "message": str(e)[:300]}
    else:
        try:
            p = pipeline.parse(engines, sentence, r.receipt)
            result = split(r.receipt, p.instruction)
        except ParseError as e:
            rec = {"error": "parse", "message": str(e)[:300]}
        except SplitError as e:
            rec = {"error": "split", "message": str(e)[:300]}
        else:
            rec = {"engines": {"reader": r.engine, "parser": p.engine}, "review": pipeline.review(check(r.receipt)),
                   "result": result.model_dump(mode="json")}
    return {"latency_s": round(time.perf_counter() - t0, 3), **rec}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--warmup-root", type=Path, required=True, help="S2 synthetic receipts; the first dev image warms up")
    ap.add_argument("--resume", action="store_true", help="keep bills already written; without it, --out must not exist")
    ap.add_argument("--stop-file", type=Path, help="if this file exists before a bill, stop there with exit code 7")
    args = ap.parse_args(argv)

    from aitra.app.interfaces import engines_from_env
    from aitra.provenance import provenance
    from aitra.reader.data import load_split

    ids = read_ids(args.ids)
    if args.out.exists() and not args.resume:
        raise SystemExit(f"{args.out} exists; use --resume")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = done_ids(args.out)
    if extra := done - set(ids):
        raise SystemExit(f"{args.out} has {len(extra)} ids that are not in {args.ids}")
    todo = [i for i in ids if i not in done]
    inputs = {i: bill_inputs(args.labels, args.images, i) for i in todo}  # every label checked before any model loads
    print(f"{len(ids)} bills, {len(done)} already written, {len(todo)} to run", flush=True)

    engines = engines_from_env()
    chains = {"reader": [e.name for e in engines.readers], "parser": [e.name for e in engines.parsers]}
    t0 = time.perf_counter()
    loader = engines.start_loading()
    if loader is not None:
        loader.join()
    load_s = round(time.perf_counter() - t0, 1)
    # the pipeline under test is the models': one that did not load would make every bill a fallback run
    if down := [e.name for chain in (engines.readers, engines.parsers) for e in chain[:1] if e.is_model and not e.loaded]:
        print(f"model {', '.join(down)} did not load; nothing was run (see the error log)", flush=True)
        return 4
    warm = load_split("dev", args.warmup_root)[0]
    w = run_bill(engines, warm.image_path, WARMUP_SENTENCE)
    print(f"models loaded in {load_s} s; warm-up bill {w['latency_s']} s ({'ok' if 'result' in w else w['error']})",
          flush=True)

    with args.out.open("a", encoding="utf-8") as f:
        for k, i in enumerate(todo, 1):
            if args.stop_file is not None and args.stop_file.exists():
                print(f"stopped as asked: {len(done) + k - 1} of {len(ids)} written", flush=True)
                return 7
            image, sentence = inputs[i]
            rec = {"id": i, **run_bill(engines, image, sentence)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            print(f"{len(done) + k} of {len(ids)} written", flush=True)

    if done_ids(args.out) == set(ids):
        config = {"ids": len(ids), "chains": chains, "budget_gib": engines.models.budget_gib,
                  "reader_adapter_env": os.environ.get("AITRA_READER_ADAPTER", ""),
                  "parser_adapter_env": os.environ.get("AITRA_PARSER_ADAPTER", ""),
                  "load_s_last_process": load_s, "warmup": {"image": warm.image_path.name, "latency_s": w["latency_s"]},
                  "resumed": bool(done), "rounding": "aitra.calc default"}
        meta = args.out.with_suffix(".meta.json")
        meta.write_text(json.dumps({"provenance": provenance(config, SEED)}, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        print(f"complete: {len(ids)} of {len(ids)}; meta {meta.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
