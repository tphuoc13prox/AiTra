"""Generate a synthetic receipt set: images, `Receipt` labels, per-sample metadata and a manifest.

Output layout (``out_dir``):
    images/<id>.jpg      the receipt photo
    labels/<id>.json     aitra.schema.Receipt, exact
    meta.jsonl           one line per sample: id, split, seed, layout and noise parameters
    splits/train.txt     sample ids in the train split
    splits/dev.txt       sample ids in the dev split (for S1's synthetic baselines)
    manifest.json        counts per split, seeds, sources, provenance

The split depends only on the sample's seed string, so extending a set with ``start`` keeps every
existing sample in its split.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from collections import Counter
from importlib import resources
from pathlib import Path

import numpy as np

from aitra.provenance import provenance
from aitra.schema import Receipt

from .catalog import DEFAULT_MENU_DIR, Catalog, load_catalog
from .noise import degrade
from .render import render_receipt, usable_fonts
from .spec import arithmetic_errors, sample_receipt

GENERATOR_VERSION = "v1"  # v0: 7 Dec review set (provisional wording); v1: approved wording, training set
DEFAULT_DEV_FRACTION = 0.1
# While field_labels.json is provisional (ADR-0004, D3) a run may make at most this many images.
REVIEW_BATCH_LIMIT = 50


def load_field_labels() -> dict:
    text = resources.files("aitra.data.receipts").joinpath("field_labels.json").read_text(encoding="utf-8")
    return json.loads(text)


def _vietnamese_letters(catalog: Catalog, field_labels: dict) -> str:
    """Characters the fonts must draw: everything in the wording file, in any case."""
    chars = set()
    for v in field_labels.values():
        for s in v if isinstance(v, list) else []:
            chars |= set(s) | set(s.upper()) | set(s.lower())
    chars |= set("0123456789.,:%-()/x#")
    return "".join(sorted(chars - {"{", "}"}))


def prepare(menu_dir: Path | str = DEFAULT_MENU_DIR) -> tuple[Catalog, dict, list[str]]:
    """Load catalogue and wording, pick fonts that can draw them, drop names those fonts cannot draw."""
    catalog = load_catalog(menu_dir)
    field_labels = load_field_labels()
    fonts = usable_fonts(_vietnamese_letters(catalog, field_labels))
    if not fonts:
        raise RuntimeError("no installed font draws Vietnamese; see render.FONT_FILES")
    from .render import font_supports

    catalog_chars = {c for n in catalog.names + list(catalog.english.values()) + catalog.short_words
                     for c in n + n.lower()}
    allowed = {c for c in catalog_chars if all(font_supports(f, c) for f in fonts)} | {" "}
    return catalog.restrict_chars(allowed), field_labels, fonts


def sample_seed(seed: int, index: int) -> str:
    return f"aitra-receipts-{GENERATOR_VERSION}-{seed}-{index}"


def make_sample(index: int, seed: int, catalog: Catalog, field_labels: dict, fonts: list[str], noise: str):
    """One sample, fully determined by (seed, index) and the inputs."""
    rng = random.Random(sample_seed(seed, index))
    receipt, layout = sample_receipt(rng, catalog, field_labels, fonts)
    errors = arithmetic_errors(receipt)
    if errors:
        raise AssertionError(f"sample {index}: {errors}")
    ink = rng.randint(0, 70)
    paper = rng.randint(232, 255)
    img, render_info = render_receipt(receipt, layout, ink=ink, paper=paper)
    np_rng = np.random.default_rng([seed, index])
    photo, noise_info = degrade(img, np_rng, noise)
    meta = {
        "layout": layout.to_dict(),
        "render": {**render_info, "ink": ink, "paper": paper},
        "noise": noise_info,
    }
    return receipt, photo, meta


def split_of(seed: int, index: int, dev_fraction: float) -> str:
    """'dev' or 'train', from a hash of the sample seed (stable when a set is extended)."""
    digest = hashlib.sha256(sample_seed(seed, index).encode("utf-8")).digest()
    return "dev" if int.from_bytes(digest[:8], "big") / 2**64 < dev_fraction else "train"


def generate(out_dir: Path | str, n: int, seed: int, menu_dir: Path | str = DEFAULT_MENU_DIR,
             noise: str = "light", start: int = 0, dev_fraction: float = DEFAULT_DEV_FRACTION,
             allow_provisional_scale: bool = False) -> dict:
    out = Path(out_dir)
    catalog, field_labels, fonts = prepare(menu_dir)
    provisional = str(field_labels.get("_status", "")).upper().startswith("PROVISIONAL")
    if provisional and n > REVIEW_BATCH_LIMIT and not allow_provisional_scale:
        raise RuntimeError(
            f"field_labels.json is still provisional (ADR-0004, D3): at most {REVIEW_BATCH_LIMIT} "
            "review images until Phuoc decides the wording")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    counts: Counter = Counter()
    meta_lines = []
    split_ids: dict[str, list[str]] = {"train": [], "dev": []}
    for i in range(start, start + n):
        sid = f"syn-{GENERATOR_VERSION}-{seed}-{i:06d}"
        receipt, photo, meta = make_sample(i, seed, catalog, field_labels, fonts, noise)
        quality = meta["noise"].get("jpeg_quality", 95)
        buf = io.BytesIO()
        photo.save(buf, "JPEG", quality=quality)
        (out / "images" / f"{sid}.jpg").write_bytes(buf.getvalue())
        (out / "labels" / f"{sid}.json").write_text(
            receipt.model_dump_json(indent=2), encoding="utf-8")
        split = split_of(seed, i, dev_fraction)
        split_ids[split].append(sid)
        L = meta["layout"]
        counts.update([f"split_{split}", f"noise_{meta['noise']['level']}", f"paper_{L['paper_mm']}mm", f"vat_{L['vat_mode']}", f"style_{meta['render']['item_style_effective']}",
                       f"font_{L['font']}", "unit_price_shown" if receipt.items[0].unit_price is not None else "unit_price_hidden"])
        counts["discount"] += receipt.discount > 0
        counts["service_fee"] += receipt.service_fee > 0
        counts["subtotal_printed"] += receipt.subtotal is not None
        counts["items_total"] += len(receipt.items)
        counts["items_english"] += L["english_items"]
        counts["items_qty_gt1"] += sum(it.quantity != 1 for it in receipt.items)
        meta_lines.append(json.dumps({"id": sid, "index": i, "split": split, "seed": sample_seed(seed, i), **meta},
                                     ensure_ascii=False))
    (out / "meta.jsonl").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
    (out / "splits").mkdir(exist_ok=True)
    for name, ids in split_ids.items():
        (out / "splits" / f"{name}.txt").write_text("".join(f"{x}\n" for x in ids), encoding="utf-8")

    source = {}
    src_file = Path(menu_dir) / "SOURCE.json"
    if src_file.exists():
        source = json.loads(src_file.read_text(encoding="utf-8"))
    config = {
        "generator": f"aitra.data.receipts {GENERATOR_VERSION}",
        "n": n, "start": start, "seed": seed, "noise": noise, "dev_fraction": dev_fraction,
        "fonts": fonts,
        "field_labels_status": field_labels.get("_status"),
        "catalog": {"names": len(catalog.names), "english": len(catalog.english),
                    "priced_names": len(catalog.prices), "price_pool": len(catalog.price_pool),
                    "files_sha256": catalog.files_sha256},
    }
    manifest = {
        "dataset": "aitra-synthetic-receipts",
        "version": GENERATOR_VERSION,
        "use": ("review only: field wording provisional (ADR-0004, D3)" if provisional
                else "train/dev for the receipt reader; never for evaluating on real receipts"),
        "count": n,
        "splits": {k: len(v) for k, v in split_ids.items()},
        "dev_fraction": dev_fraction,
        "seed": seed,
        "id_range": [start, start + n - 1],
        "sources": {"smartmenu": source},
        "counts": dict(sorted(counts.items())),
        "provenance": provenance(config, seed),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def check_dir(out_dir: Path | str) -> list[str]:
    """Validate every label in a generated directory; returns a list of problems (empty = fine)."""
    out = Path(out_dir)
    problems = []
    labels = sorted((out / "labels").glob("*.json"))
    if not labels:
        return [f"no labels in {out / 'labels'}"]
    for path in labels:
        try:
            r = Receipt.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as e:  # pydantic.ValidationError or JSON error
            problems.append(f"{path.name}: {e}")
            continue
        problems += [f"{path.name}: {e}" for e in arithmetic_errors(r)]
        if not (out / "images" / f"{path.stem}.jpg").exists():
            problems.append(f"{path.name}: image missing")
    if (out / "splits").exists():
        train = set((out / "splits" / "train.txt").read_text(encoding="utf-8").split())
        dev = set((out / "splits" / "dev.txt").read_text(encoding="utf-8").split())
        ids = {p.stem for p in labels}
        if train & dev:
            problems.append(f"{len(train & dev)} id(s) in both train and dev")
        if (train | dev) != ids:
            problems.append(f"splits do not match labels: {len(ids - train - dev)} unsplit, "
                            f"{len((train | dev) - ids)} without label")
    return problems
