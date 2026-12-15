"""Synthetic receipt data (S2 v1), the framing augmentation and model inputs for Qwen2-VL.

Frozen settings: docs/experiments/reader-ft-plan.md.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from aitra.paths import DATA_ROOT, SYNTHETIC_DIR
from aitra.reader.prompt import MAX_TARGET_TOKENS, format_target, user_text
from aitra.schema import Receipt

SYN_V1 = SYNTHETIC_DIR / "receipts" / "v1"
SYN_V2 = SYNTHETIC_DIR / "receipts" / "v2"
READER_DIR = DATA_ROOT / "reader"
DEV_GOLD = READER_DIR / "synthetic-v1-dev-gold.jsonl"
DEV_GOLD_V2 = READER_DIR / "synthetic-v2-dev-gold.jsonl"
DATASETS = {"v1": SYN_V1, "v2": SYN_V2}
DEV_GOLDS = {"v1": DEV_GOLD, "v2": DEV_GOLD_V2}

MIN_PIXELS = 256 * 28 * 28


@dataclass(frozen=True)
class Sample:
    id: str
    image_path: Path
    receipt: Receipt | None
    noise_level: str | None = None  # S2 meta.noise.level: none / light / heavy (v1, v2), photo (v2)


def noise_levels(root: Path) -> dict[str, str]:
    """id -> S2 ``meta.noise.level`` from ``meta.jsonl`` (empty if the file is missing)."""
    meta = root / "meta.jsonl"
    if not meta.exists():
        return {}
    out = {}
    for line in meta.read_text(encoding="utf-8").splitlines():
        if line.strip():
            m = json.loads(line)
            out[m["id"]] = (m.get("noise") or {}).get("level")
    return out


def load_split(split: str, root: Path = SYN_V1) -> list[Sample]:
    """Samples of an S2 split ("train" or "dev"), in split-file order."""
    ids = [line.strip() for line in (root / "splits" / f"{split}.txt").read_text(encoding="utf-8").splitlines()
           if line.strip()]
    levels = noise_levels(root)
    out = []
    for i in ids:
        lab = json.loads((root / "labels" / f"{i}.json").read_text(encoding="utf-8"))
        out.append(Sample(i, root / "images" / f"{i}.jpg", Receipt.model_validate(lab), levels.get(i)))
    return out


def training_pool(parts: list[dict[str, Any]]) -> list[Sample]:
    """The training samples named by config ``data.train``: per part, an S2 split, optionally a seeded
    random subset of ``n`` samples (``random.Random(sample_seed).sample``). Parts are concatenated."""
    out: list[Sample] = []
    for part in parts:
        samples = load_split(part["split"], DATASETS[part["dataset"]])
        n = part.get("n")
        if n is not None and n < len(samples):
            samples = random.Random(part["sample_seed"]).sample(samples, n)
        out += samples
    return out


def write_dev_gold(path: Path = DEV_GOLD, root: Path = SYN_V1) -> int:
    """Dev-only gold JSONL ({"id", "receipt"}) for S5's runner. No images are copied."""
    samples = load_split("dev", root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for s in samples:
            f.write(json.dumps({"id": s.id, "receipt": s.receipt.model_dump(mode="json")}, ensure_ascii=False) + "\n")
    return len(samples)


def open_image(path: Path) -> Image.Image:
    """RGB image with EXIF orientation applied (phone photos)."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


# --------------------------------------------------------------------------------------------
# Framing augmentation (pre-registered 2026-12-08): receipt pasted on a larger table-like canvas
# --------------------------------------------------------------------------------------------

FRAME_P = 0.5
FRAME_WIDTH_FRAC = (0.45, 0.90)
# Neutral table-like tones: greys, beiges, browns (RGB ranges).
_TONES = [((90, 90, 90), (200, 200, 200)),  # grey
          ((180, 160, 120), (235, 220, 190)),  # beige
          ((70, 45, 25), (160, 115, 75))]  # brown


def frame_rng(seed: int, epoch: int, sample_id: str) -> random.Random:
    return random.Random(f"frame-{seed}-{epoch}-{sample_id}")


def _tone(rng: random.Random) -> tuple[int, int, int]:
    lo, hi = rng.choice(_TONES)
    t = rng.random()
    return tuple(int(lo[c] + t * (hi[c] - lo[c]) + rng.uniform(-8, 8)) for c in range(3))


def _canvas(w: int, h: int, rng: random.Random) -> Image.Image:
    kind = rng.choice(["plain", "gradient", "noise"])
    a = np.array(_tone(rng), dtype=np.float32)
    if kind == "plain":
        arr = np.broadcast_to(a, (h, w, 3)).copy()
    elif kind == "gradient":
        b = np.array(_tone(rng), dtype=np.float32)
        ang = rng.uniform(0, np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = xx * np.cos(ang) + yy * np.sin(ang)
        t = (proj - proj.min()) / max(float(np.ptp(proj)), 1.0)
        arr = a + t[..., None] * (b - a)
    else:
        nrng = np.random.default_rng(rng.getrandbits(32))
        noise = nrng.normal(0, rng.uniform(8, 25), size=(max(h // 8, 1), max(w // 8, 1), 1)).astype(np.float32)
        small = Image.fromarray(np.clip(noise + 128, 0, 255).astype(np.uint8)[..., 0])
        big = np.asarray(small.resize((w, h), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2)), np.float32)
        arr = a + (big[..., None] - 128)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def frame_receipt(img: Image.Image, rng: random.Random) -> Image.Image:
    """Paste ``img`` on a canvas so it fills U(45%, 90%) of the canvas width, keeping its aspect ratio."""
    w, h = img.size
    frac = rng.uniform(*FRAME_WIDTH_FRAC)
    cw = max(int(round(w / frac)), w)
    ch = max(int(round(cw * 4 / 3)), int(round(h * 1.05)))
    canvas = _canvas(cw, ch, rng)
    x = rng.randint(0, cw - w)
    y = rng.randint(0, ch - h)
    canvas.paste(img, (x, y))
    return canvas


NO_FRAME_LEVELS = {"photo"}  # v2 photo-style samples are already framed in a scene (coordinator, 2026-12-08)


def maybe_frame(img: Image.Image, seed: int, epoch: int, sample_id: str,
                noise_level: str | None = None) -> tuple[Image.Image, bool]:
    if noise_level in NO_FRAME_LEVELS:
        return img, False
    rng = frame_rng(seed, epoch, sample_id)
    if rng.random() < FRAME_P:
        return frame_receipt(img, rng), True
    return img, False


# --------------------------------------------------------------------------------------------
# Model inputs
# --------------------------------------------------------------------------------------------


def messages(image: Image.Image, instruction: str, budget: int) -> list[dict[str, Any]]:
    return [{"role": "user", "content": [
        {"type": "image", "image": image, "min_pixels": MIN_PIXELS, "max_pixels": budget * 28 * 28},
        {"type": "text", "text": user_text(instruction)},
    ]}]


def prompt_inputs(processor, image: Image.Image, instruction: str, budget: int) -> dict[str, Any]:
    """Tokenized prompt (chat template + image) ready for generation or for appending a target."""
    from qwen_vl_utils import process_vision_info

    msgs = messages(image, instruction, budget)
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(msgs)
    return processor(text=[text], images=image_inputs, return_tensors="pt")


def prompt_inputs_batch(processor, images: list[Image.Image], instruction: str, budget: int) -> dict[str, Any]:
    """Several prompts in one batch, left-padded for generation. For one image the tensors are the
    same as ``prompt_inputs`` (no padding is added)."""
    from qwen_vl_utils import process_vision_info

    texts, image_inputs = [], []
    for image in images:
        msgs = messages(image, instruction, budget)
        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        image_inputs += process_vision_info(msgs)[0]
    tok = processor.tokenizer
    side = tok.padding_side
    tok.padding_side = "left"
    try:
        return processor(text=texts, images=image_inputs, padding=True, return_tensors="pt")
    finally:
        tok.padding_side = side


def target_ids(tokenizer, receipt: Receipt) -> list[int]:
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    return tokenizer(format_target(receipt), add_special_tokens=False)["input_ids"] + [eos]


class TooLong(ValueError):
    pass


def training_example(processor, image: Image.Image, receipt: Receipt, instruction: str, budget: int,
                     tgt: list[int] | None = None) -> dict[str, Any]:
    """input_ids / labels (-100 on the prompt) / pixel_values / image_grid_thw for one example."""
    import torch

    enc = prompt_inputs(processor, image, instruction, budget)
    tgt = tgt if tgt is not None else target_ids(processor.tokenizer, receipt)
    if len(tgt) > MAX_TARGET_TOKENS:
        raise TooLong(f"target has {len(tgt)} tokens > {MAX_TARGET_TOKENS}")
    prompt = enc["input_ids"][0].tolist()
    grid = enc["image_grid_thw"]
    return {
        "input_ids": torch.tensor([prompt + tgt]),
        "labels": torch.tensor([[-100] * len(prompt) + tgt]),
        "pixel_values": enc["pixel_values"],
        "image_grid_thw": grid,
        "image_tokens": int(grid.prod(-1).sum().item() // 4),
        "target_tokens": len(tgt),
    }
