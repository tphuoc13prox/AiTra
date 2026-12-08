"""Receipt-reader inference: ``read_receipt(image_path) -> Receipt`` for the app, and a batch CLI
that writes predictions in the format S5's runner reads (one ``<id>.json`` per image).

    PYTHONPATH=src python -m aitra.reader.infer --adapter none --split dev --out D:/AiTraData/reader/pred/zs-dev
    PYTHONPATH=src python -m aitra.reader.infer --adapter D:/AiTraData/checkpoints/reader/reader-ft/final \\
        --images <folder> --out <folder>

Each prediction file: {"id", "receipt": <dict, only if it validates>, "raw": <model text>, "latency_s"}.
Run metadata (provenance) goes to ``_run.jsonl`` in the output folder (not ``*.json``, so the
runner does not read it as a prediction).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from aitra.paths import CHECKPOINTS_DIR
from aitra.reader.config import load_config
from aitra.reader.prompt import extract_receipt, load_instruction
from aitra.schema import Receipt

FINAL_ADAPTER = CHECKPOINTS_DIR / "reader" / "reader-ft" / "final"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class ReaderError(ValueError):
    """The model output contained no valid Receipt JSON."""

    def __init__(self, raw: str):
        super().__init__("reader output is not a valid Receipt")
        self.raw = raw


class Reader:
    def __init__(self, adapter: Path | None, budget: int | None = None, decoding: dict[str, Any] | None = None):
        from aitra.reader.model import load_for_inference, load_processor

        cfg = load_config()
        self.budget = budget or cfg["budget"]
        if self.budget is None:
            raise SystemExit("image budget not set: run the fit check and amend config.json (reader-ft-plan.md)")
        self.decoding = decoding or cfg["decoding"]
        self.instruction = load_instruction()
        self.processor = load_processor(self.budget)
        self.model = load_for_inference(adapter)
        self.adapter = adapter

    def read(self, image) -> tuple[Receipt | None, str, float]:
        """(Receipt or None, raw text, latency in seconds) for a PIL image."""
        import torch

        from aitra.reader.data import prompt_inputs

        t0 = time.perf_counter()
        enc = prompt_inputs(self.processor, image, self.instruction, self.budget).to("cuda:0")
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=self.decoding["max_new_tokens"],
                                      do_sample=self.decoding["do_sample"],
                                      repetition_penalty=self.decoding["repetition_penalty"])
        raw = self.processor.tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        torch.cuda.synchronize()
        return extract_receipt(raw), raw, time.perf_counter() - t0


_READER: Reader | None = None


def read_receipt(image_path: str | Path) -> Receipt:
    """App entry point: read one receipt photo with the final adapter. Raises ReaderError if unparseable."""
    global _READER
    from aitra.reader.data import open_image

    if _READER is None:
        _READER = Reader(FINAL_ADAPTER if FINAL_ADAPTER.exists() else None)
    receipt, raw, _ = _READER.read(open_image(Path(image_path)))
    if receipt is None:
        raise ReaderError(raw)
    return receipt


def prediction_record(sample_id: str, receipt: Receipt | None, raw: str, latency: float) -> dict[str, Any]:
    rec: dict[str, Any] = {"id": sample_id}
    if receipt is not None:
        rec["receipt"] = receipt.model_dump(mode="json")
    rec["raw"] = raw
    rec["latency_s"] = round(latency, 3)
    return rec


def _inputs(args) -> list[tuple[str, Path]]:
    if args.split:
        from aitra.reader.data import load_split

        items = [(s.id, s.image_path) for s in load_split(args.split)]
    else:
        items = sorted((p.stem, p) for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if args.ids:
        keep = {line.strip() for line in Path(args.ids).read_text(encoding="utf-8").splitlines() if line.strip()}
        items = [x for x in items if x[0] in keep]
    return items[: args.limit] if args.limit else items


def main() -> None:
    from aitra.provenance import provenance
    from aitra.reader.data import open_image

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="adapter folder, or 'none' for zero-shot")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--split", choices=["train", "dev"])
    src.add_argument("--images", type=Path)
    ap.add_argument("--ids", type=Path, help="optional file with one id per line")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    adapter = None if args.adapter.lower() == "none" else Path(args.adapter)
    items = _inputs(args)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("*.json")) and not args.overwrite:
        raise SystemExit(f"{args.out} already has predictions (use --overwrite)")
    reader = Reader(adapter)
    cfg = load_config()
    run_cfg = {"component": "reader-infer", "adapter": str(adapter) if adapter else None,
               "adapter_sha256": _dir_sha256(adapter) if adapter else None, "budget": reader.budget,
               "decoding": reader.decoding, "instruction_sha256": cfg["instruction_sha256"],
               "inputs": str(args.split or args.images), "n": len(items)}
    n_ok, t_start = 0, time.time()
    for k, (sid, path) in enumerate(items, 1):
        receipt, raw, lat = reader.read(open_image(path))
        n_ok += receipt is not None
        (args.out / f"{sid}.json").write_text(
            json.dumps(prediction_record(sid, receipt, raw, lat), ensure_ascii=False), encoding="utf-8")
        if k % 25 == 0 or k == len(items):
            print(f"{k}/{len(items)} valid {n_ok}  last {lat:.1f}s", flush=True)
    meta = {"provenance": provenance(run_cfg, cfg["seed"]), "valid": n_ok, "n": len(items),
            "wall_s": round(time.time() - t_start, 1)}
    (args.out / "_run.jsonl").write_text(json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8")


def _dir_sha256(path: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(path).rglob("*")):
        if p.is_file():
            h.update(p.relative_to(path).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


if __name__ == "__main__":
    main()
