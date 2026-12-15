"""Scores on the ``speaker`` and ``shared`` dev sets next to the original sentences (parser-ft-plan.md, 2026-12-14b).

    PYTHONPATH=src python -m aitra.parser.probe_report --pred speaker=<jsonl> --pred shared=<jsonl> \\
        --base dev=<jsonl> --base dev_unseen=<jsonl> --out results/parser-ft/probe-<name>.json

Exact match is S5's ``score_split``. The output holds counts, rates, intervals and ids only.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aitra.eval import bootstrap as bs
from aitra.eval.metrics import canon_person, score_split
from aitra.parser.ft_data import SPLITS_DIR, pair_from_record
from aitra.parser.infer import decode_output
from aitra.parser.prompt import parse_json_output
from aitra.parser.speaker import SPEAKER
from aitra.provenance import provenance
from aitra.schema import SplitInstruction


def _read(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def instruction(rec: dict, n_items: int, step: bool = True) -> SplitInstruction | None:
    """LLM lines are decoded again from the raw text, with or without the output step; rules lines are read."""
    if rec["raw"] is not None:
        return (decode_output if step else parse_json_output)(rec["raw"], n_items)
    return None if rec["split"] is None else SplitInstruction.model_validate(rec["split"])


def speaker_error(pred: SplitInstruction | None, truth: SplitInstruction) -> str:
    """Why a speaker sentence is wrong, the first that applies."""
    if pred is None:
        return "no valid output"
    got, want = ({canon_person(p) for p in s.people} for s in (pred, truth))
    if canon_person(SPEAKER) not in got:
        return "speaker missing, nobody new" if not got - want else "speaker under another name"
    return "other people wrong" if got != want else "people right, items or treats wrong"


def _rate(x: list[float]) -> dict:
    if not x:
        return {"n": 0}
    return {"n": len(x), **bs.bootstrap_ci(np.array(x, dtype=float)[:, None], bs.mean(0), bs.B_DEFAULT, bs.SEED_DEFAULT).as_dict()}


def _gain(a: list[float], b: list[float]) -> dict:
    if not a:
        return {"n": 0}
    f = lambda x: np.array(x, dtype=float)[:, None]  # noqa: E731
    return {"n": len(a), **bs.paired_gain_ci(f(a), f(b), bs.mean(0), bs.B_DEFAULT, bs.SEED_DEFAULT).as_dict()}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", action="append", required=True, help="speaker=PATH or shared=PATH")
    ap.add_argument("--base", action="append", default=[], help="dev=PATH, dev_unseen=PATH: the original sentences")
    ap.add_argument("--probes", type=Path, default=SPLITS_DIR / "probes")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    preds = dict(x.split("=", 1) for x in args.pred)
    base = {i: r for x in args.base for i, r in _read(Path(x.split("=", 1)[1])).items()}
    out: dict = {"descriptive_only": True}

    def score(rec: dict, line: dict, step: bool = True) -> float:
        p = pair_from_record(rec)
        return score_split(instruction(line, len(p.items), step), p.truth, p.quantities)["exact"]

    for name, path in preds.items():
        rows, got = _read(args.probes / f"{name}.jsonl"), _read(Path(path))
        if set(rows) != set(got):
            raise SystemExit(f"{name}: {len(set(rows) ^ set(got))} ids differ between the set and the predictions")
        ok = {i: score(r, got[i]) for i, r in rows.items()}
        groups: dict[str, list[str]] = defaultdict(list)
        for i, r in rows.items():
            groups[r["split"] if name == "speaker" else f"{r['split']}/{r['variant']}"].append(i)
            groups["all" if name == "speaker" else f"all/{r['variant']}"].append(i)
            if name == "speaker":
                groups[f"{r['split']}/{r['variant']}"].append(i)
        res: dict = {"exact_match": {g: _rate([ok[i] for i in ids]) for g, ids in sorted(groups.items())}}
        if name == "speaker":
            res["without_output_step"] = {g: _rate([score(rows[i], got[i], False) for i in groups[g]])
                                          for g in ("dev", "dev_unseen", "all")}
            res["errors"] = {g: dict(Counter(speaker_error(instruction(got[i], len(rows[i]["items"])),
                                                           pair_from_record(rows[i]).truth)
                                             for i in groups[g] if not ok[i])) for g in ("dev", "dev_unseen")}
            if base:
                orig = _read(SPLITS_DIR / "pairs_dev.jsonl") | _read(SPLITS_DIR / "pairs_dev_unseen.jsonl")
                b = {i: score(orig[r["base_id"]], base[r["base_id"]]) for i, r in rows.items()}
                res["same_pairs_original_sentence"] = {g: _rate([b[i] for i in groups[g]]) for g in ("dev", "dev_unseen", "all")}
                res["speaker_minus_original"] = {g: _gain([ok[i] for i in groups[g]], [b[i] for i in groups[g]])
                                                 for g in ("dev", "dev_unseen", "all")}
        else:
            by = defaultdict(dict)
            for i, r in rows.items():
                by[r["base_id"]][r["variant"]] = ok[i]
            for v in ("named", "bare"):
                both = [x for x in by.values() if v in x]
                res[f"{v}_minus_control"] = _gain([x[v] for x in both], [x["control"] for x in both])
        res["wrong_ids"] = sorted(i for i, v in ok.items() if not v)
        out[name] = res
    out["provenance"] = provenance({k: str(v) for k, v in vars(args).items()}, bs.SEED_DEFAULT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for name in preds:
        for g, v in out[name]["exact_match"].items():
            if v["n"]:
                print(f"{name:8} {g:22} n={v['n']:4} {v['value']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]")
    return out


if __name__ == "__main__":
    main()
