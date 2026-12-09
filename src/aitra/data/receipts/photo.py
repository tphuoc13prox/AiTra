"""v2 photo transforms: a phone photo of a thermal receipt on a restaurant table (noise level ``photo``).

Compared with ``heavy`` (v1) this adds:
- thermal paper colours (white, grey, slightly yellowed; tints rare) and ink colours;
- fold lines, stronger crumple shading, edges curling up;
- procedural table backgrounds (wood, steel, plastic tablecloth, dark tables) with clutter under
  the receipt (plate and cup edges, chopsticks) and the receipt's own drop shadow;
- a hand or thumb over a corner or edge;
- crops that cut the top of the receipt (the header);
- dim, warm restaurant light, strong and phone-shaped shadows, flash hotspots, glare,
  low-light noise and blur;
- stronger perspective and rotation, receipt filling more or less of the frame.

Labels: the render gives pixel boxes of every priced line, the totals block and the merchant
(``render_receipt`` -> ``info["text_boxes"]``). They are padded by the largest paper displacement and
mapped through the same perspective. The frame always contains every priced line and total, and a hand
is only drawn where it does not touch them. The merchant is either fully in the frame or fully cut off
by the top edge; when it is cut off, ``params["merchant_visible"]`` is False and the label's merchant
becomes null (done by the generator). Nothing else in the label changes.

Legibility: after lighting, noise and blur, the contrast between ink and paper is measured inside every
priced-line box (ink positions known from the render). If the faintest box is below ``MIN_CONTRAST``,
all lighting, shadow, noise and blur strengths are scaled down together (``SOFTEN_STEPS``) and redone;
``params["soften"]`` records the factor used and ``params["contrast"]`` the result.

All randomness comes from the ``numpy.random.Generator`` passed in.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .noise import _jpeg, _motion_blur, perspective_coeffs, remap, smooth_field

MAX_LONG_SIDE = 2000  # px of the output photo
# Text size at the reader's input. S1's frozen plan (reader-ft-plan "Image budget") resizes every image to
# at most B*28^2 pixels with B in {1280, 1024, 768}; we size for the worst case B = 768. The printed font
# size (em, before any photo step) times the paper's local scale must stay >= MIN_TEXT_PX_MODEL there.
MODEL_MAX_PIXELS = 768 * 28 * 28
# Rotation: mostly near level (clipped normal), sometimes clearly tilted. With ~25 px row pitch on 58 mm
# paper, about 3-4 degrees already moves the right column by one row; ``params["row_drift"]`` records it.
ANGLE_SMALL_P, ANGLE_SMALL_SD, ANGLE_SMALL_LIM = 0.90, 1.0, 3.0
ANGLE_BIG = (3.0, 8.0)
CORNER_JITTER_MAX = 0.01
MIN_TEXT_PX_MODEL = 11.0
MIN_SCALE = 0.75  # never shrink the printed text more than this (18 px font -> 13.5 px)
HAND_P = 0.3  # chance of trying to draw a hand (skipped when no placement avoids the priced lines)
HEADER_CUT_P = 0.15  # chance that the frame's top edge cuts into the header
# Lighting, shadows, noise and blur are scaled by these factors in turn until the faintest priced line
# reaches MIN_CONTRAST (mean paper minus mean ink luminance, 0-255, measured before JPEG).
SOFTEN_STEPS = (1.0, 0.75, 0.5, 0.3, 0.15, 0.0)
MIN_CONTRAST = 35.0


def _r(x: float, nd: int = 3) -> float:
    return round(float(x), nd)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def apply_homography(c: list[float], pts):
    """Map points with PIL-style perspective coefficients (a..h)."""
    a, b, cc, d, e, f, g, h = c
    out = []
    for x, y in pts:
        den = g * x + h * y + 1.0
        out.append(((a * x + b * y + cc) / den, (d * x + e * y + f) / den))
    return out


def _bbox(pts) -> list[float]:
    xs = [x for x, _ in pts]
    ys = [y for _, y in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _blur_mask(mask: Image.Image, radius: float) -> np.ndarray:
    return np.asarray(mask.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255.0


def _ellipse(cx: float, cy: float, a: float, b: float, ang: float, n: int = 36) -> list[tuple[float, float]]:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = a * np.cos(t), b * np.sin(t)
    return [(float(cx + xi * np.cos(ang) - yi * np.sin(ang)), float(cy + xi * np.sin(ang) + yi * np.cos(ang)))
            for xi, yi in zip(x, y)]


def _rot_rect(cx, cy, length, width, ang, taper: float = 1.0) -> list[tuple[float, float]]:
    ca, sa = np.cos(ang), np.sin(ang)
    hl, hw = length / 2, width / 2
    local = [(-hl, -hw), (hl, -hw * taper), (hl, hw * taper), (-hl, hw)]
    return [(float(cx + x * ca - y * sa), float(cy + x * sa + y * ca)) for x, y in local]


# ------------------------------------------------------------------------------------------- paper

PAPER_KINDS = {"white": 0.45, "grey": 0.25, "yellowed": 0.22, "tinted": 0.08}
_TINTS = [(1.0, 0.90, 0.93), (0.90, 0.95, 1.0), (0.91, 1.0, 0.92), (1.0, 0.98, 0.80)]


def _paper(gray: np.ndarray, rng: np.random.Generator, p: dict):
    """Faded ink, crumple, folds and curl, then paper and ink colours.

    Returns rgb, alpha, max displacement and where the ink was printed (0..1, before fading, same warp).
    """
    h, w = gray.shape
    paper_level = float(np.percentile(gray, 90))
    ink_level = float(gray.min())
    printed = np.clip((paper_level - gray) / max(20.0, paper_level - ink_level), 0.0, 1.0)

    # Faded thermal ink.
    p["fade"] = _r(rng.uniform(0.0, 0.4))
    fade = 1.0 - p["fade"] * (smooth_field(rng, h, w, 4) * 0.5 + 0.5)
    gray = paper_level - (paper_level - gray) * fade

    # Crumple: smooth warp plus shading from a random height field.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    p["crumple_px"] = _r(rng.uniform(0.0, 4.0))
    cells = int(rng.integers(4, 12))
    dx = smooth_field(rng, h, w, cells) * p["crumple_px"]
    dy = smooth_field(rng, h, w, cells) * p["crumple_px"]
    shade = np.ones((h, w), dtype=np.float32)
    p["crumple_shading"] = _r(rng.uniform(0.05, 0.35))
    height = smooth_field(rng, h, w, cells * 2) + 0.5 * smooth_field(rng, h, w, min(60, cells * 5))
    gy, gx = np.gradient(height)
    light = rng.uniform(0, 2 * np.pi)
    slope = gx * np.cos(light) + gy * np.sin(light)
    slope = slope / max(1e-6, float(np.abs(slope).max()))
    shade *= 1.0 + p["crumple_shading"] * 0.5 * slope

    # Fold lines: a shading step across the fold, a dark crease with a highlight, a small kink.
    folds, kink_max = [], 0.0
    for _ in range(int(rng.choice(4, p=[0.3, 0.35, 0.25, 0.1]))):
        horizontal = bool(rng.random() < 0.8)
        tilt = rng.uniform(-0.06, 0.06)
        if horizontal:
            pos = rng.uniform(0.12, 0.88) * h
            d = (yy - pos) * np.cos(tilt) - (xx - w / 2) * np.sin(tilt)
            normal = (-np.sin(tilt), np.cos(tilt))
        else:
            pos = rng.uniform(0.25, 0.75) * w
            d = (xx - pos) * np.cos(tilt) + (yy - h / 2) * np.sin(tilt)
            normal = (np.cos(tilt), np.sin(tilt))
        side = float(rng.choice([-1.0, 1.0]))
        step, soft = rng.uniform(0.03, 0.14), rng.uniform(3, 30)
        crease, kink = rng.uniform(0.05, 0.25), rng.uniform(0.0, 2.5)
        shade *= 1.0 - step * _sigmoid(side * d / soft)
        shade *= 1.0 - crease * np.exp(-(d / 1.2) ** 2) + 0.6 * crease * np.exp(-((d - 2.5 * side) / 1.8) ** 2)
        bump = kink * np.exp(-(d / rng.uniform(4, 15)) ** 2)
        dx += bump * normal[0]
        dy += bump * normal[1]
        kink_max = max(kink_max, kink)
        folds.append({"horizontal": horizontal, "pos": _r(pos, 1), "step": _r(step), "crease": _r(crease)})
    p["folds"] = folds

    # Edges curling up: the left/right edges pull inward and darken.
    p["curl_px"] = _r(rng.uniform(2.0, 9.0)) if rng.random() < 0.55 else 0.0
    if p["curl_px"]:
        e = max(8.0, 0.1 * w)
        prof_l, prof_r = np.exp(-xx / e), np.exp(-(w - 1 - xx) / e)
        amp_l = 0.6 + 0.4 * smooth_field(rng, h, 1, 3)
        amp_r = 0.6 + 0.4 * smooth_field(rng, h, 1, 3)
        dx += p["curl_px"] * (-amp_l * prof_l + amp_r * prof_r)
        cshade = rng.uniform(0.05, 0.25)
        shade *= 1.0 - cshade * (prof_l * amp_l + prof_r * amp_r)

    gray = remap(gray, yy + dy, xx + dx, paper_level)
    printed = remap(printed, yy + dy, xx + dx, 0.0)
    alpha = remap(np.ones_like(gray), yy + dy, xx + dx, 0.0)
    disp = p["crumple_px"] + kink_max + p["curl_px"] + 3.0

    # Paper and ink colours.
    kinds = list(PAPER_KINDS)
    kind = str(rng.choice(kinds, p=list(PAPER_KINDS.values())))
    if kind == "white":
        paper_rgb = np.array([1.0, 1.0, rng.uniform(0.97, 1.01)]) * rng.uniform(0.95, 1.0)
    elif kind == "grey":
        g = rng.uniform(0.80, 0.92)
        paper_rgb = np.array([g, g, g * rng.uniform(0.98, 1.02)])
    elif kind == "yellowed":
        paper_rgb = np.array([1.0, rng.uniform(0.94, 0.98), rng.uniform(0.80, 0.90)]) * rng.uniform(0.90, 0.98)
    else:
        paper_rgb = np.array(_TINTS[int(rng.integers(len(_TINTS)))]) * rng.uniform(0.92, 1.0)
    v = rng.uniform(10, 70)
    purple = bool(rng.random() < 0.25)  # thermal ink often prints dark violet-grey
    ink_rgb = np.array([v * 1.15 + 10, v * 0.85, v * 1.4 + 15]) if purple else np.array([v, v, v * rng.uniform(0.95, 1.1)])
    p["paper"] = {"kind": kind, "rgb": [_r(c * 255, 1) for c in paper_rgb], "ink": [_r(c, 1) for c in ink_rgb]}
    cov = np.clip((paper_level - gray) / max(20.0, paper_level - ink_level), 0.0, 1.0)[..., None]
    rgb = (paper_rgb * 255.0)[None, None, :] * (1.0 - cov) + ink_rgb[None, None, :] * cov
    rgb = rgb * shade[..., None] + rng.normal(0.0, rng.uniform(0.5, 2.5), size=(h, w, 1))
    return rgb.astype(np.float32), alpha, disp, printed


# -------------------------------------------------------------------------------------- background

BACKGROUNDS = {"wood": 0.30, "steel": 0.15, "tablecloth": 0.25, "dark": 0.15, "plain": 0.15}


def _rotated_coords(rng, H, W):
    t = rng.uniform(0, np.pi)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return xx * np.cos(t) + yy * np.sin(t), -xx * np.sin(t) + yy * np.cos(t)


def _background(rng: np.random.Generator, H: int, W: int, p: dict) -> np.ndarray:
    kinds = list(BACKGROUNDS)
    kind = str(rng.choice(kinds, p=list(BACKGROUNDS.values())))
    info: dict = {"kind": kind}
    if kind == "wood":
        palette = [(196, 154, 108), (160, 110, 70), (120, 78, 48), (82, 52, 34), (150, 86, 58), (210, 180, 140)]
        base = np.array(palette[int(rng.integers(len(palette)))], dtype=np.float32) * rng.uniform(0.9, 1.1)
        u, _ = _rotated_coords(rng, H, W)
        period = rng.uniform(6, 22)
        warp = smooth_field(rng, H, W, int(rng.integers(3, 8))) * rng.uniform(4, 15)
        grain = np.sin(2 * np.pi * (u + warp) / period)
        plank_w = rng.uniform(120, 400)
        plank = np.floor((u - u.min()) / plank_w).astype(np.int64)
        offs = rng.uniform(-0.12, 0.12, size=int(plank.max()) + 1)
        seam = np.exp(-(((u - u.min()) % plank_w) / 1.5) ** 2) * (0.35 if rng.random() < 0.7 else 0.0)
        val = 1.0 + 0.10 * grain + 0.05 * smooth_field(rng, H, W, 30) + offs[plank] - seam
        bg = base[None, None, :] * val[..., None]
    elif kind == "steel":
        base = rng.uniform(140, 200) * np.array([0.97, 0.99, 1.02], dtype=np.float32)
        u, v = _rotated_coords(rng, H, W)
        idx = (u - u.min()).astype(np.int64)
        line = rng.normal(0, 1, size=int(idx.max()) + 2)
        line = np.convolve(line, np.ones(2) / 2, mode="same")
        band_c, band_w = rng.uniform(v.min(), v.max()), rng.uniform(0.1, 0.4) * (v.max() - v.min() + 1)
        band = np.exp(-((v - band_c) / band_w) ** 2)
        val = 1.0 + 0.04 * line[idx] + 0.12 * smooth_field(rng, H, W, 3) + rng.uniform(0.05, 0.3) * band
        bg = base[None, None, :] * val[..., None]
    elif kind == "tablecloth":
        colours = [(200, 40, 45), (40, 80, 170), (40, 130, 70), (230, 120, 30), (30, 30, 35), (120, 40, 120)]
        col = np.array(colours[int(rng.integers(len(colours)))], dtype=np.float32)
        white = np.array([240, 240, 232], dtype=np.float32) * rng.uniform(0.9, 1.0)
        u, v = _rotated_coords(rng, H, W)
        s = rng.uniform(14, 45)
        pattern = str(rng.choice(["gingham", "stripes", "dots"]))
        if pattern == "gingham":
            mix = ((np.floor(u / s) % 2) + (np.floor(v / s) % 2)) / 2
        elif pattern == "stripes":
            mix = np.floor(u / s) % 2
        else:
            du, dv = (u % s) - s / 2, (v % s) - s / 2
            mix = (du ** 2 + dv ** 2 < (s * rng.uniform(0.2, 0.4)) ** 2).astype(np.float32)
        info["pattern"] = pattern
        bg = white * (1 - mix[..., None]) + col * mix[..., None]
        bg = bg * (1.0 + 0.08 * smooth_field(rng, H, W, int(rng.integers(3, 9))))[..., None]
    elif kind == "dark":
        base = rng.uniform(18, 55) * rng.uniform(0.9, 1.1, size=3).astype(np.float32)
        bg = base[None, None, :] * (1.0 + 0.15 * smooth_field(rng, H, W, 6))[..., None]
        bg = bg + rng.normal(0, 5, size=(H, W, 1))
    else:
        base = rng.uniform(140, 230) * np.array([1.0, rng.uniform(0.95, 1.0), rng.uniform(0.85, 1.0)],
                                                dtype=np.float32)
        bg = base[None, None, :] * (1.0 + 0.06 * smooth_field(rng, H, W, int(rng.integers(3, 10))))[..., None]
    p["background"] = info
    return bg.astype(np.float32)


def _clutter(rng: np.random.Generator, bg: np.ndarray, p: dict) -> np.ndarray:
    """Plate and cup edges and chopsticks on the table (always under the receipt)."""
    H, W = bg.shape[:2]
    items = []
    n = int(rng.integers(1, 4)) if rng.random() < 0.5 else 0
    for _ in range(n):
        kind = str(rng.choice(["plate", "cup", "chopsticks"], p=[0.4, 0.3, 0.3]))
        layer = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(layer)
        shapes = []  # (mask polygon/ellipse, colour)
        m = min(W, H)
        if kind == "plate":
            cx, cy = rng.uniform(-0.2, 1.2) * W, rng.uniform(-0.2, 1.2) * H
            r = rng.uniform(0.25, 0.55) * m
            c = rng.uniform(222, 248)
            col = np.array([c, c, c * rng.uniform(0.94, 1.0)])
            shapes = [(_ellipse(cx, cy, r, r, 0, 90), col), (_ellipse(cx, cy, r * 0.8, r * 0.8, 0, 90), col * 0.9),
                      (_ellipse(cx, cy, r * 0.77, r * 0.77, 0, 90), col * 0.97)]
        elif kind == "cup":
            cx, cy = rng.uniform(-0.1, 1.1) * W, rng.uniform(-0.1, 1.1) * H
            r = rng.uniform(0.05, 0.11) * m
            cup = np.array([[235, 235, 230], [200, 60, 50], [60, 90, 150], [220, 220, 215]][int(rng.integers(4))],
                           dtype=np.float32)
            drink = np.array([[120, 70, 30], [50, 30, 20], [150, 160, 80], [200, 210, 215]][int(rng.integers(4))],
                             dtype=np.float32)
            shapes = [(_ellipse(cx, cy, r, r, 0, 60), cup), (_ellipse(cx, cy, r * 0.85, r * 0.85, 0, 60), drink)]
        else:
            ang = rng.uniform(0, np.pi)
            cx, cy = rng.uniform(0, W), rng.uniform(0, H)
            length = rng.uniform(0.5, 1.1) * max(W, H)
            width = rng.uniform(0.006, 0.012) * max(W, H)
            gap = rng.uniform(1.5, 4) * width
            col = np.array([[205, 165, 110], [30, 30, 30], [150, 30, 30], [220, 190, 140]][int(rng.integers(4))],
                           dtype=np.float32)
            for k in (-0.5, 0.5):
                ox, oy = -np.sin(ang) * gap * k, np.cos(ang) * gap * k
                shapes.append((_rot_rect(cx + ox, cy + oy, length, width, ang + rng.uniform(-0.03, 0.03), 0.6), col))
        for poly, _ in shapes[:1] if kind != "chopsticks" else shapes:
            draw.polygon(poly, fill=255)
        # Soft shadow of the object, then the object itself.
        off = rng.uniform(3, 12, size=2)
        sh = _blur_mask(layer, rng.uniform(4, 12))
        sh = np.roll(sh, (int(off[1]), int(off[0])), axis=(0, 1))
        bg = bg * (1.0 - 0.35 * sh)[..., None]
        for poly, col in shapes:
            ml = Image.new("L", (W, H), 0)
            ImageDraw.Draw(ml).polygon(poly, fill=255)
            mk = _blur_mask(ml, 0.8)[..., None]
            shading = 1.0 + 0.05 * rng.uniform(-1, 1)
            bg = bg * (1 - mk) + (col * shading)[None, None, :] * mk
        items.append(kind)
    p["clutter"] = items
    return bg


# ------------------------------------------------------------------------------------------- hand

SKIN = [(234, 192, 160), (224, 172, 140), (198, 140, 105), (168, 112, 80), (120, 80, 55)]


def _hand_mask(rng, quad, protected: np.ndarray, paper_w: float, tries: int = 8):
    """A thumb (and palm, sometimes a second finger) over a corner or edge that avoids ``protected``."""
    H, W = protected.shape
    q = np.array(quad, dtype=np.float64)
    centroid = q.mean(axis=0)
    for attempt in range(tries):
        if rng.random() < 0.6:
            i = int(rng.integers(4))
            anchor = q[i]
            out = anchor - centroid
            where = f"corner{i}"
        else:
            i = int(rng.integers(4))
            a, b = q[i], q[(i + 1) % 4]
            anchor = a + (b - a) * rng.uniform(0.2, 0.8)
            edge = b - a
            out = np.array([edge[1], -edge[0]])
            if np.dot(out, anchor - centroid) < 0:
                out = -out
            where = f"edge{i}"
        axis = out / max(1e-6, np.linalg.norm(out))
        jitter = rng.uniform(-0.5, 0.5)
        axis = np.array([axis[0] * np.cos(jitter) - axis[1] * np.sin(jitter),
                         axis[0] * np.sin(jitter) + axis[1] * np.cos(jitter)])
        tw = paper_w * rng.uniform(0.14, 0.24)
        depth = paper_w * rng.uniform(0.04, 0.22) * (0.75 ** attempt)
        length = tw * rng.uniform(2.2, 3.0)
        tip = anchor - axis * depth
        ang = float(np.arctan2(axis[1], axis[0]))
        c = tip + axis * length / 2
        polys = [_ellipse(c[0], c[1], length / 2, tw / 2, ang)]
        palm_r = tw * rng.uniform(1.6, 2.4)
        pc = tip + axis * (length * 0.95 + palm_r * 0.5)
        polys.append(_ellipse(pc[0], pc[1], palm_r * 1.2, palm_r, ang))
        if rng.random() < 0.3:  # a second finger beside the thumb
            side = np.array([-axis[1], axis[0]]) * tw * rng.choice([-1.0, 1.0]) * 0.95
            c2 = c + side + axis * length * 0.15
            polys.append(_ellipse(c2[0], c2[1], length * 0.45, tw * 0.42, ang + rng.uniform(-0.2, 0.2)))
        img = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(img)
        for poly in polys:
            draw.polygon(poly, fill=255)
        mask = np.asarray(img) > 0
        if not mask.any():
            continue
        if not (mask & protected).any():
            return img, {"where": where, "width_px": _r(tw, 1), "depth_px": _r(depth, 1), "attempt": attempt}
    return None, None


def _paint_hand(rng, out: np.ndarray, img: Image.Image, info: dict) -> np.ndarray:
    tw = info["width_px"]
    skin = np.array(SKIN[int(rng.integers(len(SKIN)))], dtype=np.float32) * rng.uniform(0.9, 1.08)
    info["skin"] = [_r(c, 1) for c in skin]
    H, W = out.shape[:2]
    sh = _blur_mask(img, max(2.0, tw * 0.25))
    off = rng.uniform(-1, 1, size=2) * tw * 0.15
    sh = np.roll(sh, (int(off[1]), int(off[0])), axis=(0, 1))
    out = out * (1.0 - 0.35 * sh)[..., None]
    inner = _blur_mask(img, max(1.5, tw * 0.3))
    shade = (0.72 + 0.28 * inner) * (1.0 + 0.06 * smooth_field(rng, H, W, 6))
    colour = skin[None, None, :] * shade[..., None]
    m = _blur_mask(img, 1.2)[..., None]
    return out * (1 - m) + colour * m


# ------------------------------------------------------------------------------------------- main

def photo(img: Image.Image, rng: np.random.Generator, boxes: dict, debug: dict | None = None
          ) -> tuple[Image.Image, dict]:
    """The ``photo`` noise level. ``boxes`` is ``render_receipt``'s ``info["text_boxes"]``."""
    gray = np.asarray(img, dtype=np.float32)
    h, w = gray.shape
    p: dict = {"level": "photo"}
    rgb, alpha, disp, printed = _paper(gray, rng, p)

    # Geometry: rotation, keystone (phone tilted toward the table), foreshortening, corner jitter.
    if rng.random() < ANGLE_SMALL_P:
        p["angle"] = _r(np.clip(rng.normal(0.0, ANGLE_SMALL_SD), -ANGLE_SMALL_LIM, ANGLE_SMALL_LIM))
    else:
        p["angle"] = _r(rng.choice([-1.0, 1.0]) * rng.uniform(*ANGLE_BIG))
    p["keystone"] = _r(rng.uniform(-0.1, 0.25))
    p["foreshorten"] = _r(rng.uniform(0.8, 1.0))
    p["corner_jitter"] = _r(rng.uniform(0.0, CORNER_JITTER_MAX))
    src = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    ti, bi = max(p["keystone"], 0) * w / 2, max(-p["keystone"], 0) * w / 2
    hf = h * p["foreshorten"]
    base = [(ti, 0.0), (w - ti, 0.0), (w - bi, hf), (bi, hf)]
    a = np.deg2rad(p["angle"])
    cx, cy = w / 2, hf / 2
    quad = []
    for x, y in base:
        jx, jy = rng.uniform(-1, 1, size=2) * p["corner_jitter"] * np.array([w, h])
        x, y = x + jx, y + jy
        quad.append((float(cx + (x - cx) * np.cos(a) - (y - cy) * np.sin(a)),
                     float(cy + (x - cx) * np.sin(a) + (y - cy) * np.cos(a))))
    fwd = perspective_coeffs(src, quad)  # paper px -> table plane

    # Row drift: how many row pitches the right end of a printed row sits above or below its left end.
    pitch = float(boxes.get("font_px", 18)) * 1.35
    drift = 0.0
    for yc in sorted({round((b[1] + b[3]) / 2) for b in boxes.get("label", [])}):
        (xa, ya), (xb, yb), (_, y0), (_, y1) = apply_homography(
            fwd, [(12.0, yc), (w - 12.0, yc), (w / 2, yc), (w / 2, yc + pitch)])
        drift = max(drift, abs(yb - ya) / max(1e-6, abs(y1 - y0)))
    p["row_drift"] = _r(drift, 2)

    def polys(key):
        out = []
        for x0, y0, x1, y1 in boxes.get(key, []):
            x0, y0, x1, y1 = x0 - disp, y0 - disp, x1 + disp, y1 + disp
            out.append(apply_homography(fwd, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
        return out

    label_polys, merchant_polys = polys("label"), polys("merchant")
    if not label_polys:
        raise ValueError("photo noise needs text boxes of the priced lines")

    def area(pts):
        return 0.5 * abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1])))

    # Smallest local scale of a priced-line box (keystone and foreshortening shrink some more than others).
    lin = min(np.sqrt(area(poly) / max(1e-6, (x1 - x0 + 2 * disp) * (y1 - y0 + 2 * disp)))
              for poly, (x0, y0, x1, y1) in zip(label_polys, boxes["label"]))
    font_px = float(boxes.get("font_px", 18))
    R = _bbox(quad)
    P = _bbox([pt for poly in label_polys for pt in poly])
    M = _bbox([pt for poly in merchant_polys for pt in poly]) if merchant_polys else None

    # Frame: always contains every priced line and the totals; may cut the header.
    ref = max(R[2] - R[0], R[3] - R[1])
    edge = 6.0
    p["fill"] = fill = str(rng.choice(["loose", "tight", "far"], p=[0.6, 0.3, 0.1]))
    lo, hi = {"loose": (0.02, 0.3), "tight": (-0.06, 0.06), "far": (0.2, 0.45)}[fill]
    mL, mR, mT, mB = rng.uniform(lo, hi, size=4) * ref
    left, right = min(R[0] - mL, P[0] - edge), max(R[2] + mR, P[2] + edge)
    bottom = max(R[3] + mB, P[3] + edge)
    p["header_cut"] = bool(rng.random() < HEADER_CUT_P) and P[1] - edge > R[1]
    top = rng.uniform(R[1], P[1] - edge) if p["header_cut"] else min(R[1] - mT, P[1] - edge)
    p["merchant_visible"] = None
    if M is not None:
        if M[3] < top:
            p["merchant_visible"] = False
        else:
            p["merchant_visible"] = True
            left, right, top = min(left, M[0] - edge), max(right, M[2] + edge), min(top, M[1] - edge)
    core = [P[0] - edge, P[1] - edge, P[2] + edge, P[3] + edge]
    if p["merchant_visible"]:
        core = [min(core[0], M[0] - edge), min(core[1], M[1] - edge), max(core[2], M[2] + edge), core[3]]
    if rng.random() < 0.5:  # a phone's aspect ratio
        aspect = float(rng.choice([3 / 4, 9 / 16, 2 / 3]))
        fw, fh = right - left, bottom - top
        if fw / fh < aspect:
            extra, split = fh * aspect - fw, rng.uniform()
            left, right = left - extra * split, right + extra * (1 - split)
        else:
            extra = fw / aspect - fh
            split = 0.0 if p["merchant_visible"] is False else rng.uniform()
            top, bottom = top - extra * split, bottom + extra * (1 - split)
    p["scale"] = scale = _r(max(rng.uniform(MIN_SCALE, 1.25), 1.01 * MIN_TEXT_PX_MODEL / (font_px * lin)))
    limit = MAX_LONG_SIDE / scale
    # Largest frame (at scale 1) whose text still reaches MIN_TEXT_PX_MODEL after the reader's resize.
    max_area = MODEL_MAX_PIXELS * (font_px * lin / MIN_TEXT_PX_MODEL) ** 2

    def fits(fr):
        fw, fh = fr[2] - fr[0], fr[3] - fr[1]
        return max(fw, fh) <= limit and fw * fh <= max_area

    frame = [left, top, right, bottom]
    if not fits(frame):  # shrink the margins toward the core
        lo_f, hi_f = 0.0, 1.0
        for _ in range(30):
            f = (lo_f + hi_f) / 2
            if fits([c + (fr - c) * f for fr, c in zip(frame, core)]):
                lo_f = f
            else:
                hi_f = f
        frame = [c + (fr - c) * lo_f for fr, c in zip(frame, core)]
    left, top, right, bottom = frame
    W1, H1 = max(1, round(right - left)), max(1, round(bottom - top))
    W, H = max(1, round(W1 * scale)), max(1, round(H1 * scale))
    sx, sy = W / W1, H / H1

    def to_frame(pts):
        return [((x - left) * sx, (y - top) * sy) for x, y in pts]

    # Paper onto the frame (warp at scale 1, then an antialiased resize).
    rgba = np.dstack([rgb.clip(0, 255), (alpha * 255.0).clip(0, 255)]).astype(np.uint8)
    quad1 = [(x - left, y - top) for x, y in quad]
    paper = Image.fromarray(rgba, "RGBA").transform((W1, H1), Image.PERSPECTIVE, perspective_coeffs(quad1, src),
                                                    Image.BICUBIC)
    ink_img = Image.fromarray((printed * 255.0).clip(0, 255).astype(np.uint8), "L").transform(
        (W1, H1), Image.PERSPECTIVE, perspective_coeffs(quad1, src), Image.BILINEAR)
    if (W, H) != (W1, H1):
        paper = paper.resize((W, H), Image.BICUBIC)
        ink_img = ink_img.resize((W, H), Image.BILINEAR)
    quad_f = to_frame(quad)
    label_f = [to_frame(poly) for poly in label_polys]
    merchant_f = [to_frame(poly) for poly in merchant_polys] if p["merchant_visible"] else []
    p["frame"] = [W, H]
    # Em height of the smallest priced-line text after S1's resize to MODEL_MAX_PIXELS (no upscaling).
    p["text_px_model"] = _r(font_px * lin * sx * min(1.0, float(np.sqrt(MODEL_MAX_PIXELS / (W * H)))), 1)
    p["label_inside"] = all(0 <= x <= W and 0 <= y <= H for poly in label_f for x, y in poly)
    prot_img = Image.new("L", (W, H), 0)
    pd = ImageDraw.Draw(prot_img)
    for poly in label_f + merchant_f:
        pd.polygon(poly, fill=255)
    protected = np.asarray(prot_img) > 0

    # Table, clutter under the receipt, the receipt's drop shadow, the receipt.
    out = _background(rng, H, W, p)
    out = _clutter(rng, out, p)
    pa = np.asarray(paper, dtype=np.float32)
    a_img = paper.getchannel("A")
    off = rng.uniform(2, 10, size=2) * scale
    psh = np.roll(_blur_mask(a_img, rng.uniform(4, 12)), (int(off[1]), int(off[0])), axis=(0, 1))
    out = out * (1.0 - rng.uniform(0.2, 0.45) * psh)[..., None]
    am = pa[..., 3:4] / 255.0
    out = out * (1 - am) + pa[..., :3] * am

    # A hand over a corner or edge, never over a priced line, the totals or a visible merchant.
    p["hand"] = None
    hand_img = None
    if rng.random() < HAND_P:
        hand_img, hand = _hand_mask(rng, quad_f, protected, w * sx)
        if hand_img is not None:
            out = _paint_hand(rng, out, hand_img, hand)
            p["hand"] = hand

    # Everything after this point is lighting, noise and blur. Their random draws are made once; if the
    # priced lines come out too faint, all of them are scaled down together (``soften``) and redone.
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    p["phone_shadow"], phone_mask = 0.0, None
    if rng.random() < 0.2:  # a phone held above the table
        p["phone_shadow"] = _r(rng.uniform(0.2, 0.45))
        sl = Image.new("L", (W, H), 0)
        pcx, pcy = rng.uniform(0, W), rng.choice([rng.uniform(-0.1, 0.25), rng.uniform(0.75, 1.1)]) * H
        ImageDraw.Draw(sl).polygon(_rot_rect(pcx, pcy, 0.5 * max(W, H), 0.25 * max(W, H), rng.uniform(0, np.pi)),
                                   fill=255)
        phone_mask = _blur_mask(sl, rng.uniform(20, 60))
    p["shadow"], half_mask = 0.0, None
    if rng.random() < 0.35:  # an arm or a person: a darkened half-plane
        p["shadow"] = _r(rng.uniform(0.15, 0.5))
        t = rng.uniform(0, 2 * np.pi)
        d = (xx - W * rng.uniform(0.2, 0.8)) * np.cos(t) + (yy - H * rng.uniform(0.2, 0.8)) * np.sin(t)
        half_mask = _sigmoid(d / (max(W, H) * rng.uniform(0.02, 0.12)))

    # Restaurant light: dim or normal, colour cast, ramp and vignette, flash hotspot, glare.
    dim = bool(rng.random() < 0.35)
    p["gain"] = gain = _r(rng.uniform(0.35, 0.65) if dim else rng.uniform(0.8, 1.05))
    k = rng.random()
    if k < 0.5:
        cast = [rng.uniform(1.02, 1.12), rng.uniform(0.93, 1.0), rng.uniform(0.68, 0.88)]
        p["cast"] = "warm"
    elif k < 0.62:
        cast = [rng.uniform(0.9, 0.97), rng.uniform(0.98, 1.02), rng.uniform(1.0, 1.08)]
        p["cast"] = "cool"
    else:
        cast = list(rng.uniform(0.95, 1.05, size=3))
        p["cast"] = "neutral"
    p["cast_rgb"] = [_r(c) for c in cast]
    cast_arr = np.array(p["cast_rgb"], dtype=np.float32)[None, None, :]
    p["light_ramp"], p["vignette"] = _r(rng.uniform(0, 0.4)), _r(rng.uniform(0, 0.5))
    t = rng.uniform(0, 2 * np.pi)
    ramp = np.cos(t) * xx / W + np.sin(t) * yy / H
    ramp = (ramp - ramp.min()) / max(1e-6, float(ramp.max() - ramp.min()))
    r2 = ((xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2) / 0.5
    qc = np.mean(np.array(quad_f), axis=0)
    diag = float(np.hypot(W, H))
    p["flash"], flash_g = 0.0, None
    if rng.random() < (0.45 if dim else 0.2):
        p["flash"] = _r(rng.uniform(0.2, 0.55))
        fx, fy = qc + rng.normal(0, 0.1, size=2) * np.array([W, H])
        sig = rng.uniform(0.12, 0.3) * diag
        flash_g = np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2 * sig ** 2))[..., None]
    p["glare"], glare_g = 0.0, None
    if rng.random() < 0.15:  # specular glare: elongated
        p["glare"] = _r(rng.uniform(0.25, 0.55))
        gx0, gy0 = qc + rng.normal(0, 0.2, size=2) * np.array([W, H])
        ga = rng.uniform(0, np.pi)
        u = (xx - gx0) * np.cos(ga) + (yy - gy0) * np.sin(ga)
        v = -(xx - gx0) * np.sin(ga) + (yy - gy0) * np.cos(ga)
        su, sv = rng.uniform(0.1, 0.3) * diag, rng.uniform(0.02, 0.06) * diag
        glare_g = np.exp(-(u ** 2 / (2 * su ** 2) + v ** 2 / (2 * sv ** 2)))[..., None]

    # Sensor noise (worse in low light): luminance and chroma.
    p["sigma"] = _r(rng.uniform(1.5, 5.0) + (1.0 - gain) * rng.uniform(5, 14))
    noise_l = rng.normal(0, 1.0, size=(H, W, 1)).astype(np.float32)
    noise_c = rng.normal(0, 0.4, size=(H, W, 3)).astype(np.float32)

    # Blur: defocus or hand shake (more shake in dim light).
    p["blur"], p["motion"] = 0.0, None
    k = rng.random()
    if k < 0.4:
        p["blur"] = _r(rng.uniform(0.3, 1.3))
    elif k < 0.4 + 0.25 + (0.15 if dim else 0.0):
        p["motion"] = {"length": int(rng.integers(3, 7)), "angle": _r(rng.uniform(0, np.pi))}
    p["jpeg_first"] = int(rng.integers(40, 90)) if rng.random() < 0.5 else None
    p["jpeg_quality"] = int(rng.integers(45, 90))

    def finish(soft: float) -> Image.Image:
        o = out.copy()
        if phone_mask is not None:
            o *= (1.0 - p["phone_shadow"] * soft * phone_mask)[..., None]
        if half_mask is not None:
            o *= (1.0 - p["shadow"] * soft * half_mask)[..., None]
        g = 1.0 - (1.0 - gain) * soft
        illum = g * (1.0 - p["light_ramp"] * soft * ramp) * (1.0 - p["vignette"] * soft * r2)
        o = o * illum[..., None] * cast_arr
        if flash_g is not None:
            o = o + p["flash"] * soft * (255.0 - o) * flash_g
        if glare_g is not None:
            o = o + p["glare"] * soft * (255.0 - o.clip(0, 255)) * glare_g
        sigma = max(1.0, p["sigma"] * soft)
        o = o + (noise_l + noise_c) * sigma
        img_out = Image.fromarray(o.clip(0, 255).astype(np.uint8), "RGB")
        if p["blur"] * soft > 0.2:
            img_out = img_out.filter(ImageFilter.GaussianBlur(p["blur"] * soft))
        if p["motion"] and round(p["motion"]["length"] * soft) >= 3:
            img_out = Image.fromarray(_motion_blur(np.asarray(img_out, dtype=np.float32),
                                                   round(p["motion"]["length"] * soft), p["motion"]["angle"])
                                      .clip(0, 255).astype(np.uint8), "RGB")
        return img_out

    # Legibility of every priced line: (mean paper - mean ink) luminance inside each text box,
    # with the ink positions known from the render. The worst box must reach MIN_CONTRAST.
    seg_img = Image.new("I", (W, H), 0)
    sd = ImageDraw.Draw(seg_img)
    for i, poly in enumerate(label_f + merchant_f):
        sd.polygon(poly, fill=i + 1)
    seg = np.asarray(seg_img).astype(np.int64)
    ink_f = np.asarray(ink_img)
    nseg = len(label_f) + len(merchant_f) + 1
    ink_px, paper_px = (ink_f > 153) & (seg > 0), (ink_f < 8) & (seg > 0) & (am[..., 0] > 0.95)

    def legibility(img_out: Image.Image) -> float:
        Y = np.asarray(img_out, dtype=np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        ci = np.bincount(seg[ink_px], minlength=nseg)
        cp = np.bincount(seg[paper_px], minlength=nseg)
        si = np.bincount(seg[ink_px], weights=Y[ink_px], minlength=nseg)
        sp = np.bincount(seg[paper_px], weights=Y[paper_px], minlength=nseg)
        ok = (ci >= 4) & (cp >= 10)
        ok[0] = False
        if not ok.any():
            return 255.0
        return float(np.min(sp[ok] / cp[ok] - si[ok] / ci[ok]))

    for soft in SOFTEN_STEPS:
        photo_img = finish(soft)
        contrast = legibility(photo_img)
        if contrast >= MIN_CONTRAST:
            break
    p["soften"], p["contrast"] = soft, _r(contrast, 1)
    if p["jpeg_first"]:
        photo_img = _jpeg(photo_img, p["jpeg_first"])
    if debug is not None:
        debug.update(protected=protected, label_polys=label_f, merchant_polys=merchant_f, quad=quad_f,
                     merchant_all=[to_frame(poly) for poly in merchant_polys],
                     hand=None if hand_img is None else np.asarray(hand_img) > 0, size=(W, H))
    return photo_img, p
