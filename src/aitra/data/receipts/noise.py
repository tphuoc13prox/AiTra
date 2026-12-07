"""Photo-like degradation of a clean render. v0 has 'none' and 'light'; 'heavy' comes on 11 Dec."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

NOISE_LEVELS = ("none", "light")


def degrade(img: Image.Image, rng: np.random.Generator, level: str) -> tuple[Image.Image, dict]:
    """Return an RGB image and the parameters used. Text stays fully legible at 'light'."""
    if level not in NOISE_LEVELS:
        raise ValueError(f"noise level {level!r} not in {NOISE_LEVELS}")
    tint = np.array([255, 252, 245], dtype=np.float32) / 255.0
    if level == "none":
        arr = np.asarray(img, dtype=np.float32)[..., None] * tint
        return Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGB"), {"level": level}

    params = {
        "level": level,
        "angle": float(rng.uniform(-3.0, 3.0)),
        "blur": float(rng.uniform(0.0, 0.9)),
        "sigma": float(rng.uniform(0.0, 6.0)),
        "shade": float(rng.uniform(0.0, 0.25)),
        "pad": int(rng.integers(20, 80)),
        "background": [int(v) for v in rng.integers(60, 200, size=3)],
        "jpeg_quality": int(rng.integers(70, 96)),
    }
    gray = np.asarray(img, dtype=np.float32)
    h, w = gray.shape
    # Uneven lighting: a linear shade across the paper in a random direction.
    theta = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w]
    ramp = (np.cos(theta) * xx / w + np.sin(theta) * yy / h)
    ramp = (ramp - ramp.min()) / max(1e-6, ramp.max() - ramp.min())
    gray = gray * (1.0 - params["shade"] * ramp)
    gray = gray + rng.normal(0.0, params["sigma"], size=gray.shape)
    rgb = (gray[..., None] * tint).clip(0, 255).astype(np.uint8)
    paper = Image.fromarray(rgb, "RGB")

    pad = params["pad"]
    canvas = Image.new("RGB", (w + 2 * pad, h + 2 * pad), tuple(params["background"]))
    canvas.paste(paper, (pad, pad))
    canvas = canvas.rotate(params["angle"], resample=Image.BICUBIC, expand=True,
                           fillcolor=tuple(params["background"]))
    if params["blur"] > 0.05:
        canvas = canvas.filter(ImageFilter.GaussianBlur(params["blur"]))
    return canvas, params
