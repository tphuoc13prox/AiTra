"""Existing dev predictions scored again on the cleaned sets (split-data-gen-plan.md, Amendment 2026-12-14b).

    PYTHONPATH=src python -m aitra.parser.clean_report --out results/parser-ft/clean-dev.json

No model runs. Each cleaned number stands next to the original one and the one on the dropped pairs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aitra.data.splits.clean import CLEAN_DIR
from aitra.eval import bootstrap as bs
from aitra.eval.metrics import score_split
from aitra.parser.ft_data import SPLITS_DIR, pair_from_record
from aitra.parser.probe_report import _gain, _rate, _read, instruction
from aitra.provenance import provenance

SYSTEMS = {"ft1": {"dev": "ft1-ep2-dev", "dev_unseen": "ft1-dev_unseen"},
           **{s: {"dev": f"{s}-dev", "dev_unseen": f"{s}-dev_unseen"} for s in ("rules", "rules-v3")},
           "zs192": {"dev": "zs-dev", "dev_unseen": "zs-dev_unseen"}}  # zs512 only ran on a sample of 300


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", type=Path, default=CLEAN_DIR)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    out: dict = {"descriptive_only": True}
    for split in ("dev", "dev_unseen"):
        rows = _read(SPLITS_DIR / f"pairs_{split}.jsonl")
        kept = set(_read(args.clean / f"pairs_{split}.jsonl"))
        groups = {"original": list(rows), "cleaned": [i for i in rows if i in kept], "dropped": [i for i in rows if i not in kept]}
        ok = {}
        for name, files in SYSTEMS.items():
            got = _read(SPLITS_DIR / "pred" / f"{files[split]}.jsonl")
            if set(got) != set(rows):
                raise SystemExit(f"{files[split]}: the ids are not those of {split}")
            pairs = {i: pair_from_record(r) for i, r in rows.items()}
            ok[name] = {i: score_split(instruction(got[i], len(p.items)), p.truth, p.quantities)["exact"] for i, p in pairs.items()}
        res = {n: {g: _rate([v[i] for i in ids]) for g, ids in groups.items()} for n, v in ok.items()}
        for other in ("rules", "rules-v3"):
            res[f"ft1_minus_{other}"] = {g: _gain([ok["ft1"][i] for i in ids], [ok[other][i] for i in ids]) for g, ids in groups.items()}
        res["ft1_wrong_ids_cleaned"] = sorted(i for i in groups["cleaned"] if not ok["ft1"][i])
        out[split] = res
        for n in (*SYSTEMS, "ft1_minus_rules", "ft1_minus_rules-v3"):
            print(f"{split:10} {n:18}", *(f"{g} n={v['n']} {v['value']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]" for g, v in res[n].items()))
    out["provenance"] = provenance({"systems": SYSTEMS, "clean": str(args.clean)}, bs.SEED_DEFAULT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
