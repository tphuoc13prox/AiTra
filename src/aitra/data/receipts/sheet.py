"""Contact sheets of random samples from a generated set, for a human look."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def contact_sheet(set_dir: Path | str, n: int = 24, seed: int = 0, per_sheet: int = 12, cols: int = 4,
                  cell: tuple[int, int] = (420, 560), out_dir: Path | str | None = None) -> list[Path]:
    """Pick ``n`` random images (fixed ``seed``), write sheets of ``per_sheet`` tiles and copy the originals.

    Output goes to ``<set_dir>/review/`` by default: ``contact_sheet_<k>.jpg``, ``images/`` (the picked
    originals) and ``picked.json`` (ids with their noise level).
    """
    root = Path(set_dir)
    out = Path(out_dir) if out_dir else root / "review"
    meta = {}
    for line in (root / "meta.jsonl").read_text(encoding="utf-8").splitlines():
        m = json.loads(line)
        meta[m["id"]] = m
    picked = random.Random(seed).sample(sorted(meta), min(n, len(meta)))
    (out / "images").mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    sheets = []
    for k in range(0, len(picked), per_sheet):
        ids = picked[k:k + per_sheet]
        rows = -(-len(ids) // cols)
        sheet = Image.new("RGB", (cols * cell[0], rows * (cell[1] + 24)), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        for j, sid in enumerate(ids):
            src = root / "images" / f"{sid}.jpg"
            shutil.copy2(src, out / "images" / src.name)
            with Image.open(src) as im:
                tile = ImageOps.contain(im.convert("RGB"), cell)
            x, y = (j % cols) * cell[0], (j // cols) * (cell[1] + 24)
            sheet.paste(tile, (x + (cell[0] - tile.width) // 2, y + 24))
            draw.text((x + 4, y + 3), f"{sid[-6:]}  {meta[sid]['noise']['level']}", fill=(0, 0, 0), font=font)
        path = out / f"contact_sheet_{k // per_sheet + 1}.jpg"
        sheet.save(path, quality=88)
        sheets.append(path)
    (out / "picked.json").write_text(json.dumps(
        [{"id": s, "split": meta[s]["split"], "noise": meta[s]["noise"]["level"]} for s in picked], indent=2),
        encoding="utf-8")
    return sheets
