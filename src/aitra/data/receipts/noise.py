"""Photo-like degradation of a clean render.

Levels:
- ``none``:  the clean render on a paper tint.
- ``light``: small tilt, slight blur and noise, mild shade (the v0 review set; unchanged since v0).
- ``heavy``: a phone photo of a handled receipt: faded thermal ink, crumple (warp + crease shading),
  perspective and tilt, table background, cast shadow, uneven lighting, blur or motion blur,
  resampling, sensor noise, colour cast, double JPEG.
- ``mixed``: per sample, one of the above (weights in ``MIX_WEIGHTS``), chosen from the same seed.
- ``photo`` (v2): a hand-held phone photo in a restaurant; see ``photo.py``. Needs the render's text
  boxes so that priced lines and totals always stay visible.
- ``mixed_photo`` (v2 sets): per sample, light, heavy or photo (weights in ``MIX_PHOTO_WEIGHTS``).

The v1 levels (none, light, heavy, mixed) are unchanged: same seed, same bytes.

Labels never change with noise, with one exception: a ``photo`` crop may cut the merchant line off
the top of the frame, and then the generator sets the label's merchant to null.
All randomness comes from the ``numpy.random.Generator`` passed in, so a (seed, index) pair
always gives the same image.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter

NOISE_LEVELS = ("none", "light", "heavy", "mixed", "photo", "mixed_photo")
MIX_WEIGHTS = {"none": 0.05, "light": 0.30, "heavy": 0.65}
MIX_PHOTO_WEIGHTS = {"light": 0.05, "heavy": 0.15, "photo": 0.80}
_TINT = np.array([255, 252, 245], dtype=np.float32) / 255.0


def degrade(img: Image.Image, rng: np.random.Generator, level: str,
            boxes: dict | None = None) -> tuple[Image.Image, dict]:
    """Return an RGB image and the parameters used. ``img`` is the clean grayscale render;
    ``boxes`` is ``render_receipt``'s ``info["text_boxes"]`` (needed by ``photo``)."""
    if level not in NOISE_LEVELS:
        raise ValueError(f"noise level {level!r} not in {NOISE_LEVELS}")
    if level == "mixed_photo":
        keys = list(MIX_PHOTO_WEIGHTS)
        level = str(rng.choice(keys, p=[MIX_PHOTO_WEIGHTS[k] for k in keys]))
        photo, params = degrade(img, rng, level, boxes)
        return photo, {**params, "mixed": True}
    if level == "photo":
        if boxes is None:
            raise ValueError("noise level 'photo' needs the render's text boxes")
        from .photo import photo as _photo

        return _photo(img, rng, boxes)
    if level == "mixed":
        keys = list(MIX_WEIGHTS)
        level = str(rng.choice(keys, p=[MIX_WEIGHTS[k] for k in keys]))
        photo, params = degrade(img, rng, level)
        return photo, {**params, "mixed": True}
    if level == "none":
        arr = np.asarray(img, dtype=np.float32)[..., None] * _TINT
        return Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGB"), {"level": level}
    if level == "light":
        return _light(img, rng)
    return _heavy(img, rng)


def _light(img: Image.Image, rng: np.random.Generator) -> tuple[Image.Image, dict]:
    params = {
        "level": "light",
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
    rgb = (gray[..., None] * _TINT).clip(0, 255).astype(np.uint8)
    paper = Image.fromarray(rgb, "RGB")

    pad = params["pad"]
    canvas = Image.new("RGB", (w + 2 * pad, h + 2 * pad), tuple(params["background"]))
    canvas.paste(paper, (pad, pad))
    canvas = canvas.rotate(params["angle"], resample=Image.BICUBIC, expand=True,
                           fillcolor=tuple(params["background"]))
    if params["blur"] > 0.05:
        canvas = canvas.filter(ImageFilter.GaussianBlur(params["blur"]))
    return canvas, params


# ---------------------------------------------------------------- heavy helpers (numpy + PIL only)

def smooth_field(rng: np.random.Generator, h: int, w: int, cells: int) -> np.ndarray:
    """Smooth random field in [-1, 1] of shape (h, w): a cells x cells grid upsampled bicubically."""
    gh = max(2, round(cells * h / max(h, w)))
    gw = max(2, round(cells * w / max(h, w)))
    grid = rng.uniform(-1.0, 1.0, size=(gh, gw)).astype(np.float32)
    field = np.asarray(Image.fromarray(grid, "F").resize((w, h), Image.BICUBIC), dtype=np.float32)
    m = np.abs(field).max()
    return field / m if m > 0 else field


def remap(arr: np.ndarray, map_y: np.ndarray, map_x: np.ndarray, fill: float) -> np.ndarray:
    """Bilinear sampling of a 2-D array at (map_y, map_x); outside pixels get ``fill``."""
    h, w = arr.shape
    y0 = np.floor(map_y).astype(np.int64)
    x0 = np.floor(map_x).astype(np.int64)
    fy, fx = map_y - y0, map_x - x0
    padded = np.pad(arr, 1, constant_values=fill)
    y0c = np.clip(y0 + 1, 0, h + 1)
    x0c = np.clip(x0 + 1, 0, w + 1)
    y1c = np.clip(y0 + 2, 0, h + 1)
    x1c = np.clip(x0 + 2, 0, w + 1)
    top = padded[y0c, x0c] * (1 - fx) + padded[y0c, x1c] * fx
    bot = padded[y1c, x0c] * (1 - fx) + padded[y1c, x1c] * fx
    return (top * (1 - fy) + bot * fy).astype(np.float32)


def perspective_coeffs(dst: list[tuple[float, float]], src: list[tuple[float, float]]) -> list[float]:
    """Coefficients for PIL's PERSPECTIVE transform mapping output points ``dst`` to input ``src``."""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(dst, src):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs += [u, v]
    return np.linalg.solve(np.array(rows, dtype=np.float64), np.array(rhs, dtype=np.float64)).tolist()


def _motion_blur(arr: np.ndarray, length: int, angle: float) -> np.ndarray:
    acc = np.zeros_like(arr, dtype=np.float32)
    offsets = [(round(i * np.sin(angle)), round(i * np.cos(angle))) for i in range(-(length // 2), length // 2 + 1)]
    for dy, dx in offsets:
        acc += np.roll(arr, (dy, dx), axis=(0, 1))
    return acc / len(offsets)


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _heavy(img: Image.Image, rng: np.random.Generator) -> tuple[Image.Image, dict]:
    gray = np.asarray(img, dtype=np.float32)
    h, w = gray.shape
    paper_level = float(np.percentile(gray, 90))
    p: dict = {"level": "heavy"}

    # 1. Faded thermal ink: ink is lighter in some regions.
    p["fade"] = float(rng.uniform(0.0, 0.45))
    fade = 1.0 - p["fade"] * (smooth_field(rng, h, w, 4) * 0.5 + 0.5)
    gray = paper_level - (paper_level - gray) * fade

    # 2. Crumple: smooth warp of the paper and shading from a random height field.
    p["crumple_px"] = float(rng.uniform(0.0, 3.5))
    p["crease_shading"] = float(rng.uniform(0.0, 0.25))
    cells = int(rng.integers(4, 10))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = smooth_field(rng, h, w, cells) * p["crumple_px"]
    dy = smooth_field(rng, h, w, cells) * p["crumple_px"]
    gray = remap(gray, yy + dy, xx + dx, paper_level)
    height = smooth_field(rng, h, w, cells * 2)
    gy, gx = np.gradient(height)
    light = rng.uniform(0, 2 * np.pi)
    slope = gx * np.cos(light) + gy * np.sin(light)
    slope = slope / max(1e-6, float(np.abs(slope).max()))
    gray = gray * (1.0 + p["crease_shading"] * 0.5 * slope)

    # 3. Paper into RGBA with its tint, then perspective + tilt onto a canvas.
    rgb = (gray[..., None] * _TINT).clip(0, 255).astype(np.uint8)
    paper = Image.fromarray(rgb, "RGB").convert("RGBA")
    p["angle"] = float(rng.uniform(-5.0, 5.0))
    p["corner_jitter"] = float(rng.uniform(0.0, 0.06))
    src = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    cx, cy = w / 2, h / 2
    a = np.deg2rad(p["angle"])
    dst = []
    for x, y in src:
        jx, jy = rng.uniform(-1, 1, size=2) * p["corner_jitter"] * np.array([w, h])
        rx = cx + (x - cx) * np.cos(a) - (y - cy) * np.sin(a) + jx
        ry = cy + (x - cx) * np.sin(a) + (y - cy) * np.cos(a) + jy
        dst.append((float(rx), float(ry)))
    margin = int(rng.integers(15, 90))
    min_x = min(x for x, _ in dst) - margin
    min_y = min(y for _, y in dst) - margin
    dst = [(x - min_x, y - min_y) for x, y in dst]
    size = (int(max(x for x, _ in dst) + margin), int(max(y for _, y in dst) + margin))
    p["corners"] = [[round(x, 1), round(y, 1)] for x, y in dst]
    warped = paper.transform(size, Image.PERSPECTIVE, perspective_coeffs(dst, src), Image.BICUBIC)

    # 4. Table background: a base colour with low-frequency texture and grain.
    base = rng.integers(40, 210, size=3).astype(np.float32)
    p["background"] = [int(v) for v in base]
    H, W = size[1], size[0]
    texture = smooth_field(rng, H, W, int(rng.integers(3, 12)))[..., None] * rng.uniform(5, 30)
    bg = base[None, None, :] + texture + rng.normal(0, 4, size=(H, W, 1))
    canvas = Image.fromarray(bg.clip(0, 255).astype(np.uint8), "RGB")
    canvas.paste(warped, (0, 0), warped)
    out = np.asarray(canvas, dtype=np.float32)

    # 5. Cast shadow (hand or phone): a darkened half-plane with a soft edge.
    p["shadow"] = 0.0
    if rng.random() < 0.6:
        p["shadow"] = float(rng.uniform(0.15, 0.55))
        t = rng.uniform(0, 2 * np.pi)
        yy2, xx2 = np.mgrid[0:H, 0:W].astype(np.float32)
        d = (xx2 - W * rng.uniform(0.2, 0.8)) * np.cos(t) + (yy2 - H * rng.uniform(0.2, 0.8)) * np.sin(t)
        softness = max(W, H) * rng.uniform(0.02, 0.12)
        mask = 1.0 / (1.0 + np.exp(-d / softness))
        out = out * (1.0 - p["shadow"] * mask)[..., None]

    # 6. Uneven lighting: linear ramp plus vignette.
    p["light_ramp"] = float(rng.uniform(0.0, 0.35))
    p["vignette"] = float(rng.uniform(0.0, 0.35))
    yy2, xx2 = np.mgrid[0:H, 0:W].astype(np.float32)
    t = rng.uniform(0, 2 * np.pi)
    ramp = np.cos(t) * xx2 / W + np.sin(t) * yy2 / H
    ramp = (ramp - ramp.min()) / max(1e-6, float(ramp.max() - ramp.min()))
    r2 = ((xx2 / W - 0.5) ** 2 + (yy2 / H - 0.5) ** 2) / 0.5
    out = out * ((1.0 - p["light_ramp"] * ramp) * (1.0 - p["vignette"] * r2))[..., None]

    # 7. Colour cast (white balance) and sensor noise.
    p["color_cast"] = [round(float(v), 3) for v in rng.uniform(0.88, 1.08, size=3)]
    p["sigma"] = float(rng.uniform(1.0, 9.0))
    out = out * np.array(p["color_cast"], dtype=np.float32) + rng.normal(0, p["sigma"], size=out.shape)
    photo = Image.fromarray(out.clip(0, 255).astype(np.uint8), "RGB")

    # 8. Blur: defocus or hand shake.
    p["blur"], p["motion"] = 0.0, None
    kind = rng.random()
    if kind < 0.45:
        p["blur"] = float(rng.uniform(0.3, 1.2))
        photo = photo.filter(ImageFilter.GaussianBlur(p["blur"]))
    elif kind < 0.7:
        length, angle = int(rng.integers(3, 6)), float(rng.uniform(0, np.pi))
        p["motion"] = {"length": length, "angle": round(angle, 3)}
        photo = Image.fromarray(_motion_blur(np.asarray(photo, dtype=np.float32), length, angle)
                                .clip(0, 255).astype(np.uint8), "RGB")

    # 9. Resampling (camera resolution) and a first JPEG pass (messaging apps recompress).
    p["scale"] = float(rng.uniform(0.75, 1.5))
    photo = photo.resize((max(1, round(photo.width * p["scale"])), max(1, round(photo.height * p["scale"]))),
                         Image.BICUBIC)
    p["jpeg_first"] = int(rng.integers(40, 90)) if rng.random() < 0.5 else None
    if p["jpeg_first"]:
        photo = _jpeg(photo, p["jpeg_first"])
    p["jpeg_quality"] = int(rng.integers(45, 90))  # applied by the writer when saving
    return photo, p
