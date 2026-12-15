"""OCR + regex receipt-reader baseline (reader-ft-plan.md, baseline 2).

EasyOCR 1.7.2 (``lang_list=["vi"]``: CRAFT detector + latin_g2 recogniser, weights in
D:/AiTraData/models/easyocr) finds text boxes; fixed rules turn them into a ``Receipt``.
The rules were written and tuned only on 50 training images (``DEV_RULE_IDS`` seed below) and
frozen before any dev or real image was scored.

    PYTHONPATH=src python -m aitra.reader.ocr_regex --split dev --out D:/AiTraData/reader/pred/ocr-dev
    PYTHONPATH=src python -m aitra.reader.ocr_regex --rule-dev        # the 50 training images only

Each prediction file: {"id", "receipt" (only if valid), "raw": <OCR lines joined by newlines>, "latency_s"}.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import time
import unicodedata
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from aitra.paths import DATA_ROOT
from aitra.schema import LineItem, Receipt

EASYOCR_DIR = DATA_ROOT / "models" / "easyocr"
RULE_VERSION = "ocr-regex-v1.1"  # v1.1: crash fix only, same output wherever v1 did not crash
RULE_DEV_SEED = 1207
RULE_DEV_N = 50


# --------------------------------------------------------------------------------------------
# OCR
# --------------------------------------------------------------------------------------------

_OCR = None


def pin_cpu() -> None:
    """Hide all GPUs from this process before torch touches CUDA. The OCR device is pinned to CPU for
    every scored run (v1 dev, v2 dev, Gate 2; plan amendment 2026-12-10), and no CUDA context is created."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def ocr_engine(gpu: bool = False):
    global _OCR
    if _OCR is None:
        if not gpu:
            pin_cpu()
        import easyocr

        _OCR = easyocr.Reader(["vi"], gpu=gpu, model_storage_directory=str(EASYOCR_DIR),
                              user_network_directory=str(EASYOCR_DIR / "user_network"),
                              download_enabled=False, verbose=False)
    return _OCR


def ocr_boxes(image, gpu: bool = False) -> list[dict[str, Any]]:
    """[{x0, y0, x1, y1, text, conf}] for a PIL image."""
    import numpy as np

    out = []
    for box, text, conf in ocr_engine(gpu).readtext(np.array(image), detail=1, paragraph=False):
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        out.append({"x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys), "text": text, "conf": float(conf)})
    return out


# --------------------------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------------------------


def group_lines(boxes: list[dict[str, Any]]) -> list[str]:
    """Boxes -> text lines, top to bottom; a box joins a line when its vertical centre is within
    half the median box height of the line's centre. Boxes in a line are ordered left to right."""
    if not boxes:
        return []
    med_h = statistics.median(b["y1"] - b["y0"] for b in boxes)
    lines: list[list[dict[str, Any]]] = []
    for b in sorted(boxes, key=lambda b: (b["y0"] + b["y1"]) / 2):
        cy = (b["y0"] + b["y1"]) / 2
        if lines:
            cur = lines[-1]
            ly = statistics.mean((x["y0"] + x["y1"]) / 2 for x in cur)
            if abs(cy - ly) <= 0.5 * med_h:
                cur.append(b)
                continue
        lines.append([b])
    return [" ".join(x["text"] for x in sorted(line, key=lambda b: b["x0"])).strip() for line in lines]


def fold(s: str) -> str:
    """Casefold, strip diacritics, đ -> d, collapse spaces (for keyword matching only)."""
    s = unicodedata.normalize("NFD", s.casefold().replace("đ", "d"))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s).strip()


def fix_numbers(s: str) -> str:
    """Undo common OCR damage inside numbers: o/O next to digits -> 0; '430. ,407' / '430 .407' -> '430.407'."""
    s = re.sub(r"(?<![\w])([xX×])\s*[lI|](?![\w])", r"\g<1>1", s)  # "xl" -> "x1"
    s = re.sub(r"(?<=[\d.,])[oO]+", lambda m: "0" * len(m.group()), s)
    s = re.sub(r"(?<![\w])[oO](?=[.,]?\d)", "0", s)
    s = re.sub(r"(\d)\s*[.,]\s+[.,]?(\d{3})\b", r"\1.\2", s)
    s = re.sub(r"(\d)\s+[.,](\d{3})\b", r"\1.\2", s)
    return s


MONEY = re.compile(r"(?<![\d.,])(\d{1,3}(?:[.,]\d{3})+|\d{5,})(?![\d])")
QTY_X = re.compile(r"(?<![\w.,])(\d{1,2}(?:[.,]\d)?)\s*[xX×](?![\w])")  # "2 x", "1,5x"
X_QTY = re.compile(r"(?<![\w])[xX×]\s*(\d{1,2}(?:[.,]\d)?)(?![\d.,]*\d{3})(?![\w])")  # "x3", "X 2"
LONE_X = re.compile(r"(?<![\w])[xX×](?![\w])")  # quantity marker whose number was not read
TRAIL_QTY = re.compile(r"(?<![\d.,])(\d{1,2}(?:[.,]\d)?)\s*$")
DATE_TIME = re.compile(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\b\d{1,2}[:.h]\d{2}(?:[:.]\d{2})?\b(?![.,]?\d)")

KW = {  # order matters: first match wins
    "ignore": ["cam on", "thank", "hen gap", "wifi", "hotline", "dia chi", "address", "ngay", "date", "gio:",
               "time", "table", "ban so", "ban:", "so hd", "invoice", "thu ngan", "cashier"],
    "subtotal": ["tam tinh", "subtotal", "sub total", "cong tien hang", "tien hang", "thanh tien hang"],
    "discount": ["giam", "discount", "khuyen mai", "chiet khau"],
    "service": ["phi dich vu", "phi phuc vu", "service", "phuc vu"],
    "vat": ["vat", "thue", "tax"],
    "total": ["tong cong", "tong tien", "tong", "thanh toan", "total", "can tra", "khach tra"],
}
HEADER_WORDS = ["ten mon", "don gia", "thanh tien", "so luong", "amount", "qty", "price"]  # column headers


def money_values(s: str) -> list[int]:
    return [int(re.sub(r"[.,]", "", m)) for m in MONEY.findall(s)]


def classify(line: str) -> str | None:
    f = fold(line)
    for kind, words in KW.items():
        if any(w in f for w in words):
            return kind
    return None


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def parse_item_line(line: str) -> tuple[str, float, int | None, int]:
    """(name, quantity, unit_price or None, amount) from a line that ends with an amount."""
    vals = money_values(line)
    amount = vals[-1]
    name_part = MONEY.split(line)[0]  # text before the first money value
    qty = 1.0
    m = QTY_X.search(name_part) or X_QTY.search(name_part)
    if m:
        qty = _num(m.group(1))
        name_part = name_part[:m.start()] + " " + name_part[m.end():]
    else:  # a small number right before the money columns: "BÒ SỐT 2 158.000", "1,5 155.000"
        t = TRAIL_QTY.search(name_part)
        if t:
            qty = _num(t.group(1))
            name_part = name_part[:t.start()]
    name_part = LONE_X.sub(" ", name_part)
    name = re.sub(r"\s+", " ", re.sub(r"[|:;=]+", " ", name_part)).strip(" -.")
    if qty <= 0 or qty > 99:
        qty = 1.0
    unit = None
    if len(vals) >= 2 and vals[-2] > 0:
        r = amount / vals[-2]
        if abs(vals[-2] * qty - amount) <= 1:
            unit = vals[-2]
        elif qty == 1.0 and 1 <= r <= 20 and abs(r * 2 - round(r * 2)) < 1e-9:  # qty column not read
            qty, unit = round(r * 2) / 2, vals[-2]
    return name, qty, unit, amount


def parse_lines(lines: list[str]) -> dict[str, Any]:
    """Fixed rules: OCR text lines -> Receipt-shaped dict (may fail validation)."""
    lines = [y for y in (DATE_TIME.sub(" ", fix_numbers(x)).strip() for x in lines) if y]
    out: dict[str, Any] = {"merchant": None, "items": [], "subtotal": None, "discount": 0, "service_fee": 0,
                           "vat": 0, "vat_included": False, "total": None}
    if lines and not re.search(r"\d", lines[0]):
        out["merchant"] = lines[0]
    pending: list[str] = []
    in_summary = False
    for line in lines:
        f = fold(line)
        if "include" in f or "da bao gom" in f or "da gom" in f:
            out["vat_included"] = True
        kind = classify(line)
        vals = [v for v in money_values(line) if v >= 1000]
        if kind == "ignore":
            continue
        if kind in ("subtotal", "discount", "service", "vat", "total"):
            if vals:
                in_summary = True
                key = {"service": "service_fee"}.get(kind, kind)
                if kind == "total":
                    out["total"] = vals[-1]  # the last total-like line wins
                elif out.get(key) in (None, 0):
                    out[key] = vals[-1]
            continue
        if in_summary:
            continue
        if not vals:
            if not (any(w in f for w in HEADER_WORDS) or f in ("mon", "sl", "gia", "item")):
                pending.append(line)
            continue
        name, qty, unit, amount = parse_item_line(line)
        if not re.search(r"[^\W\d_]", name):  # two-line style: the name was on the line(s) above
            # v1.1 (2026-12-10): no name line above and no item yet -> empty name, line skipped (was IndexError)
            name = ((pending[-1] if pending else "") if not out["items"] else " ".join(pending)).strip()
            m = QTY_X.search(name) or X_QTY.search(name)  # "x2 CƠM TẤM" on the name line
            if m:
                if qty == 1.0:
                    qty = _num(m.group(1))
                name = (name[:m.start()] + " " + name[m.end():]).strip()
        elif pending and out["items"]:  # wrapped continuation of the previous item's name
            out["items"][-1]["name"] = (out["items"][-1]["name"] + " " + " ".join(pending)).strip()
        pending = []
        if name:
            out["items"].append({"name": name, "quantity": qty, "unit_price": unit, "amount": amount})
    if out["total"] is None:
        out["total"] = sum(i["amount"] for i in out["items"])
    return out


def to_receipt(d: dict[str, Any]) -> Receipt | None:
    try:
        return Receipt(**{**d, "items": [LineItem(**i) for i in d["items"]]})
    except (ValidationError, ValueError, TypeError):
        return None


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def rule_dev_ids() -> list[str]:
    from aitra.reader.data import load_split

    ids = [s.id for s in load_split("train")]
    return sorted(random.Random(RULE_DEV_SEED).sample(ids, RULE_DEV_N))


def main() -> None:
    from aitra.provenance import provenance
    from aitra.reader.data import DATASETS, load_split, open_image

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--split", choices=["dev"])
    src.add_argument("--images", type=Path)
    src.add_argument("--rule-dev", action="store_true", help="the 50 training images used to write the rules")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, help="folder for raw OCR boxes (<id>.boxes.jsonl)")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads (keeps other jobs fed)")
    ap.add_argument("--data", choices=["v1", "v2"], default="v1", help="S2 synthetic set for --split")
    args = ap.parse_args()
    if not args.gpu:
        pin_cpu()
    import torch

    torch.set_num_threads(args.threads)

    if args.rule_dev:
        keep = set(rule_dev_ids())
        items = [(s.id, s.image_path) for s in load_split("train") if s.id in keep]
    elif args.split:
        items = [(s.id, s.image_path) for s in load_split(args.split, DATASETS[args.data])]
    else:
        items = sorted((p.stem, p) for p in args.images.iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    n_ok = n_cached = 0
    for k, (sid, path) in enumerate(items, 1):
        cached = args.cache / f"{sid}.boxes.json" if args.cache else None
        t0 = time.perf_counter()
        if cached and cached.exists():
            boxes = json.loads(cached.read_text(encoding="utf-8"))
            n_cached += 1
        else:
            boxes = ocr_boxes(open_image(path), gpu=args.gpu)
            if cached:
                cached.write_text(json.dumps(boxes, ensure_ascii=False), encoding="utf-8")
        lines = group_lines(boxes)
        receipt = to_receipt(parse_lines(lines))
        lat = time.perf_counter() - t0
        rec: dict[str, Any] = {"id": sid}
        if receipt is not None:
            rec["receipt"] = receipt.model_dump(mode="json")
            n_ok += 1
        rec["raw"] = "\n".join(lines)
        rec["latency_s"] = round(lat, 3)
        (args.out / f"{sid}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        if k % 25 == 0 or k == len(items):
            print(f"{k}/{len(items)} valid {n_ok}", flush=True)
    device = {"easyocr_device": ocr_engine(args.gpu).device, "torch_num_threads": torch.get_num_threads(),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "torch_cuda_initialized": torch.cuda.is_initialized(), "boxes_from_cache": n_cached}
    meta = {"provenance": provenance({"component": "ocr-regex", "rule_version": RULE_VERSION,
                                      "engine": "easyocr 1.7.2 vi", "gpu": args.gpu, "device": device,
                                      "inputs": "rule-dev-50" if args.rule_dev else (f"{args.data}/{args.split}" if args.split else str(args.images)),
                                      "n": len(items)}, RULE_DEV_SEED), "valid": n_ok, "n": len(items)}
    (args.out / "_run.jsonl").write_text(json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
