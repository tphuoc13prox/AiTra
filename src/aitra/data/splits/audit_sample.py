"""The sample of the second D2 audit (split-data-gen-plan.md, Amendment 2026-12-14b).

    PYTHONPATH=src python -m aitra.data.splits.audit_sample     # writes v1-clean/audit-d2b-sample.json

50 pairs of the cleaned train split, none from a template of the first audit or of the draft sample: two template fills of each first
pattern (one without and one with a treat clause where both exist), the rest random paraphrases.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from aitra.data.splits.clean import CLEAN_DIR
from aitra.eval.manifest import sha256_file
from aitra.paths import RESULTS_DIR

N, SEED = 50, 20261216  # 20261215 was the draft S3 read while changing the filter


def draw(recs: list[dict], seen_templates: set[str], n: int = N, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    recs = sorted((r for r in recs if r["template"] not in seen_templates), key=lambda r: r["id"])
    fills = [r for r in recs if r["source"] == "template"]
    out: list[dict] = []
    treats: Counter = Counter({p: 0 for r in fills for p in r["seed_ids"][1:]})
    for pattern in sorted({r["seed_ids"][0] for r in fills}):
        mine = [r for r in fills if r["seed_ids"][0] == pattern]
        plain, treat = [r for r in mine if len(r["seed_ids"]) == 1], [r for r in mine if len(r["seed_ids"]) > 1]
        picked = [rng.choice(plain)] if plain else []
        while treat and len(picked) < 2:  # the treat pattern used least so far, so that all of them are seen
            have = {r["seed_ids"][1] for r in treat} - {r["seed_ids"][1] for r in picked if len(r["seed_ids"]) > 1}
            least = min(treats[p] for p in have)
            p = rng.choice(sorted(x for x in have if treats[x] == least))
            treats[p] += 1
            picked.append(rng.choice([r for r in treat if r["seed_ids"][1] == p]))
        out += picked
    para = [r for r in recs if r["source"] == "paraphrase"]
    by_template: dict[str, list[dict]] = {}
    for r in para:
        by_template.setdefault(r["template"], []).append(r)
    for t in rng.sample(sorted(by_template), n - len(out)):  # two versions of one template say nearly the same
        out.append(rng.choice(by_template[t]))
    rng.shuffle(out)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=CLEAN_DIR / "pairs_train.jsonl")
    ap.add_argument("--seen", type=Path, nargs="*", help="JSON files whose 'marks' keys are ids already read",
                    default=[RESULTS_DIR / "split-data-gen" / n for n in ("d2-audit.json", "d2b-draft-ids.json")])
    ap.add_argument("--out", type=Path, default=CLEAN_DIR / "audit-d2b-sample.json")
    args = ap.parse_args(argv)
    with args.pairs.open(encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    seen = {i.rsplit("-", 1)[0] for p in args.seen for i in json.loads(p.read_text(encoding="utf-8"))["marks"]}
    sample = draw(recs, seen)
    by = Counter(r["source"] for r in sample)
    doc = {"pairs_sha256": sha256_file(args.pairs), "seed": SEED, "n": len(sample), "by_source": dict(by),
           "pairs_by_source": dict(Counter(r["source"] for r in recs)),
           "sample": [{"id": r["id"], "source": r["source"], "patterns": r["seed_ids"]} for r in sample]}
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(sample), dict(by), "first patterns", len({r["seed_ids"][0] for r in sample}),
          "treat patterns", dict(Counter(p for r in sample for p in r["seed_ids"][1:])))


if __name__ == "__main__":
    main()
