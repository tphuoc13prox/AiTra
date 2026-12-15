"""Receipt-reader inference: ``read_receipt(image_path) -> Receipt`` for the app, and a batch CLI
that writes predictions in the format S5's runner reads (one ``<id>.json`` per image).

    PYTHONPATH=src python -m aitra.reader.infer --adapter none --split dev --out D:/AiTraData/reader/pred/zs-dev
    PYTHONPATH=src python -m aitra.reader.infer --adapter D:/AiTraData/checkpoints/reader/reader-ft/step-01198 \\
        --images <folder> --out <folder>

Each prediction file: {"id", "receipt": <dict, only if it validates>, "raw": <model text>, "latency_s"}.
Run metadata (provenance) goes to ``_run.jsonl`` in the output folder (not ``*.json``, so the
runner does not read it as a prediction).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from aitra.paths import CHECKPOINTS_DIR
from aitra.reader.config import load_config
from aitra.reader.prompt import extract_receipt, load_instruction
from aitra.schema import Receipt

# The frozen checkpoint (amendment 2026-12-11, results/reader-ft/selection-loss.json).
FINAL_ADAPTER = CHECKPOINTS_DIR / "reader" / "reader-ft" / "step-01198"
ADAPTER_ENV = "AITRA_READER_ADAPTER"  # adapter directory for read_receipt; "none" = zero-shot base
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class ReaderError(ValueError):
    """The model output contained no valid Receipt JSON."""

    def __init__(self, raw: str):
        super().__init__("reader output is not a valid Receipt")
        self.raw = raw


class Reader:
    def __init__(self, adapter: Path | None, budget: int | None = None, decoding: dict[str, Any] | None = None):
        from aitra.reader.model import apply_memory_cap, load_for_inference, load_processor

        cfg = load_config()
        self.budget = budget or cfg["budget"]
        if self.budget is None:
            raise SystemExit("image budget not set: run the fit check and amend config.json (reader-ft-plan.md)")
        self.decoding = decoding or cfg["decoding"]
        self.instruction = load_instruction()
        self.processor = load_processor(self.budget)
        self.memory_cap = apply_memory_cap(cfg["memory_cap_gib"])
        self.model = load_for_inference(adapter)
        self.adapter = adapter

    def read(self, image) -> tuple[Receipt | None, str, float]:
        """(Receipt or None, raw text, latency in seconds) for a PIL image."""
        return self.read_batch([image])[0]

    def read_batch(self, images: list) -> list[tuple[Receipt | None, str, float]]:
        """read() for several images in one greedy batch. The latency given to each image is the
        batch wall time divided by the batch size (a throughput figure, not a per-receipt latency)."""
        import torch

        t0 = time.perf_counter()
        raws = generate_raw(self.model, self.processor, images, self.instruction, self.budget, self.decoding)
        torch.cuda.synchronize()
        share = (time.perf_counter() - t0) / len(images)
        return [(extract_receipt(raw), raw, share) for raw in raws]


def generate_raw(model, processor, images: list, instruction: str, budget: int, decoding: dict[str, Any],
                 device: str = "cuda:0") -> list[str]:
    """Greedy outputs for a batch of images (left padding). Batch 1 gives the same inputs as before."""
    import torch

    from aitra.reader.data import prompt_inputs_batch

    enc = prompt_inputs_batch(processor, images, instruction, budget).to(device)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=decoding["max_new_tokens"], do_sample=decoding["do_sample"],
                             repetition_penalty=decoding["repetition_penalty"])
    n_in = enc["input_ids"].shape[1]
    return [processor.tokenizer.decode(row[n_in:], skip_special_tokens=True) for row in out]


_READER: Reader | None = None


def app_adapter() -> Path | None:
    """Adapter directory for read_receipt: AITRA_READER_ADAPTER, or the frozen checkpoint if unset or empty.
    None (zero-shot base) only for an explicit "none". A missing adapter raises: the app must never
    answer with the base model while it claims to run the fine-tuned reader."""
    value = os.environ.get(ADAPTER_ENV, "").strip()
    if value.lower() == "none":
        return None
    path = Path(value) if value else FINAL_ADAPTER
    missing = [n for n in ("adapter_config.json", "adapter_model.safetensors") if not (path / n).is_file()]
    if missing:
        raise FileNotFoundError(f"reader adapter not found: {path} has no {' or '.join(missing)}. Set {ADAPTER_ENV} "
                                f"to the adapter folder, or to \"none\" for the zero-shot base model.")
    return path


def read_receipt(image_path: str | Path) -> Receipt:
    """App entry point: read one receipt photo with app_adapter(). Raises ReaderError if unparseable,
    FileNotFoundError if the adapter is missing."""
    global _READER
    from aitra.reader.data import open_image

    if _READER is None:
        _READER = Reader(app_adapter())
    receipt, raw, _ = _READER.read(open_image(Path(image_path)))
    if receipt is None:
        raise ReaderError(raw)
    return receipt


def write_prediction(out: Path, rec: dict[str, Any]) -> Path:
    """Atomic write: a run cut mid-image leaves no partial <id>.json (only a .tmp, overwritten later)."""
    import os

    path = out / f"{rec['id']}.json"
    tmp = out / f"{rec['id']}.json.tmp"
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def existing_prediction_ok(out: Path, sample_id: str) -> bool:
    """True if <id>.json exists, parses, and is a complete prediction record for this id."""
    path = out / f"{sample_id}.json"
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return rec.get("id") == sample_id and "raw" in rec and "latency_s" in rec


def prediction_record(sample_id: str, receipt: Receipt | None, raw: str, latency: float,
                      batch_size: int = 1) -> dict[str, Any]:
    rec: dict[str, Any] = {"id": sample_id}
    if receipt is not None:
        rec["receipt"] = receipt.model_dump(mode="json")
    rec["raw"] = raw
    rec["latency_s"] = round(latency, 3)
    if batch_size != 1:
        rec["batch_size"] = batch_size  # latency_s is then batch wall time / batch size
    return rec


def _inputs(args) -> list[tuple[str, Path]]:
    if args.split:
        from aitra.reader.data import DATASETS, load_split

        items = [(s.id, s.image_path) for s in load_split(args.split, DATASETS[args.data])]
    else:
        items = sorted((p.stem, p) for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if args.ids:
        keep = {line.strip() for line in Path(args.ids).read_text(encoding="utf-8").splitlines() if line.strip()}
        items = [x for x in items if x[0] in keep]
    return items[: args.limit] if args.limit else items


def main() -> None:
    from aitra.provenance import provenance
    from aitra.reader.data import open_image
    from aitra.reader.model import runtime_env

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="adapter folder, or 'none' for zero-shot")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--split", choices=["train", "dev"])
    src.add_argument("--images", type=Path)
    ap.add_argument("--data", choices=["v1", "v2"], default="v1", help="S2 synthetic set for --split")
    ap.add_argument("--ids", type=Path, help="optional file with one id per line")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="keep valid existing <id>.json predictions and run only the missing or damaged ones")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="images per greedy batch (left padding); speed only, see the plan amendment")
    args = ap.parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")

    adapter = None if args.adapter.lower() == "none" else Path(args.adapter)
    items = _inputs(args)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("*.json")) and not (args.overwrite or args.resume):
        raise SystemExit(f"{args.out} already has predictions (use --resume or --overwrite)")
    done = {sid for sid, _ in items if args.resume and existing_prediction_ok(args.out, sid)}
    todo = [(sid, path) for sid, path in items if sid not in done]
    print(f"{len(done)} valid predictions kept, {len(todo)} to run", flush=True)
    reader = Reader(adapter)
    cfg = load_config()
    run_cfg = {"component": "reader-infer", "adapter": str(adapter) if adapter else None,
               "adapter_sha256": _dir_sha256(adapter) if adapter else None, "budget": reader.budget,
               "decoding": reader.decoding, "instruction_sha256": cfg["instruction_sha256"],
               "inputs": f"{args.data}/{args.split}" if args.split else str(args.images), "n": len(items),
               "memory_cap": reader.memory_cap, "env": runtime_env(), "batch_size": args.batch_size}
    n_ok, t_start, bs = 0, time.time(), args.batch_size
    for k0 in range(0, len(todo), bs):
        chunk = todo[k0:k0 + bs]
        results = reader.read_batch([open_image(path) for _, path in chunk])
        for (sid, _), (receipt, raw, lat) in zip(chunk, results):
            n_ok += receipt is not None
            write_prediction(args.out, prediction_record(sid, receipt, raw, lat, bs))
        k = k0 + len(chunk)
        if k // 25 > k0 // 25 or k == len(todo):
            print(f"{k}/{len(todo)} valid {n_ok}  last {lat:.1f}s/image", flush=True)
    meta = {"provenance": provenance(run_cfg, cfg["seed"]), "valid_this_run": n_ok, "ran": len(todo),
            "kept": len(done), "n": len(items), "resume": args.resume, "wall_s": round(time.time() - t_start, 1)}
    with (args.out / "_run.jsonl").open("a" if args.resume else "w", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")  # one line per invocation


def _dir_sha256(path: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(path).rglob("*")):
        if p.is_file():
            h.update(p.relative_to(path).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


if __name__ == "__main__":
    main()
