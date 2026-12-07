"""CLI: generate synthetic split pairs.

Stage 1 only for now (``--template-only``: Phuoc's patterns filled by code, CPU, no model).
The paraphrase stage is added in milestone 2 after the plan review.

    PYTHONPATH=src python -m aitra.data.splits.generate --template-only \
        --seeds D:/AiTraData/synthetic/splits/seeds/seed_patterns.tsv \
        --names D:/AiTraData/synthetic/splits/seeds/names.txt \
        --receipts D:/AiTraData/synthetic/receipts --n 200 --seed 1209 --out D:/AiTraData/synthetic/splits/v0-template
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from aitra.data.splits.items import ItemSampler, load_dish_names, load_receipt_item_lists
from aitra.data.splits.sample import SampleError, sample_example
from aitra.data.splits.seeds import load_names, load_seeds
from aitra.data.splits.verify import check_invariants, rules_agree
from aitra.provenance import provenance


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=Path, required=True)
    ap.add_argument("--names", type=Path, required=True)
    ap.add_argument("--receipts", type=Path, help="folder of Receipt JSON (S2)")
    ap.add_argument("--dishes", type=Path, help="dish list .txt/.jsonl (fallback)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1209)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--template-only", action="store_true", required=True)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    patterns, joiners = load_seeds(args.seeds)
    names = load_names(args.names)
    sampler = ItemSampler(
        rng,
        receipts=load_receipt_item_lists(args.receipts) if args.receipts else None,
        dishes=load_dish_names(args.dishes) if args.dishes else None,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    stats: Counter[str] = Counter()
    with (args.out / "pairs.jsonl").open("w", encoding="utf-8") as f:
        written, tries = 0, 0
        while written < args.n and tries < args.n * 20:
            tries += 1
            try:
                item_names, quantities = sampler.sample()
                ex = sample_example(rng, patterns, joiners, names, item_names, quantities)
            except SampleError:
                stats["sample_error"] += 1
                continue
            inv = check_invariants(ex.sentence, ex)
            agree = rules_agree(ex.sentence, ex)
            stats["rules_agree" if agree else "rules_disagree"] += 1
            stats["invariants_ok" if inv.ok else "invariants_fail"] += 1
            rec = {"id": f"tpl-{written:06d}", "source": "template", **ex.to_json(),
                   "rules_agree": agree, "invariants_ok": inv.ok}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    config = {
        "stage": "template",
        "n": args.n,
        "seeds_sha256": _sha256(args.seeds),
        "names_sha256": _sha256(args.names),
        "receipts": str(args.receipts) if args.receipts else None,
        "dishes_sha256": _sha256(args.dishes) if args.dishes else None,
        "n_patterns": len(patterns),
    }
    manifest = {"files": ["pairs.jsonl"], "written": written, "stats": dict(stats),
                "provenance": provenance(config, args.seed)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest["stats"], ensure_ascii=False))


if __name__ == "__main__":
    main()
