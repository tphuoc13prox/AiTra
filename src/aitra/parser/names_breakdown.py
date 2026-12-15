"""Parser results split by sentences with and without a multi-word name (parser-ft-plan.md, 2026-12-13f).

    PYTHONPATH=src python -m aitra.parser.names_breakdown --result <S5 runner parser.json> --gold <gold> --out <json>
    # Gate 3: also --gate gate3 --who "S3+S5", right after the runner; the look is logged

Descriptive only; it never decides a gate. It reads the scores the runner already wrote and, from the
gold, only the people's names. The output holds counts, rates and intervals, no ids and no names.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from aitra.eval import bootstrap as bs
from aitra.eval import looklog
from aitra.eval.metrics import _is_anon, canon_person
from aitra.eval.run import load_gold
from aitra.provenance import provenance


def has_multiword_name(people: Iterable[str]) -> bool:
    """A gold person whose normalized name has more than one word; "Người 1..N" does not count."""
    return any(len(c.split()) > 1 and not _is_anon(c) for c in map(canon_person, people))


def breakdown(result: dict, people: dict[str, list[str]], B: int, seed: int) -> dict:
    unit = result["per_unit"]
    if list(people) != unit["ids"] and set(people) != set(unit["ids"]):
        raise SystemExit("the gold and the runner result do not have the same sentences")
    flags = np.array([has_multiword_name(people[i]) for i in unit["ids"]])
    cand, names = result["candidate"], list(result["systems"])
    ex = {n: np.array(unit[n]["rows"], dtype=float)[:, [unit[n]["cols"].index("exact")]] for n in names}
    m, out = bs.mean(0), {}
    for label, mask in (("multi_word_name", flags), ("no_multi_word_name", ~flags)):
        g: dict = {"n": int(mask.sum())}
        if g["n"]:
            g["exact_match"] = {n: bs.bootstrap_ci(x[mask], m, B, seed).as_dict() for n, x in ex.items()}
            g["gains"] = {f"{cand} - {n}": bs.paired_gain_ci(ex[cand][mask], x[mask], m, B, seed).as_dict()
                          for n, x in ex.items() if n != cand}
        out[label] = g
    return out


def main(argv: list[str] | None = None, look_log: Path = looklog.LOOK_LOG, real_dir: Path = looklog.REAL_DIR) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gate")
    ap.add_argument("--who")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    result = json.loads(args.result.read_text(encoding="utf-8"))
    if result["component"] != "parser":
        raise SystemExit("not a parser result")
    if result["real_test_set"] or looklog.is_real_path(args.gold, real_dir):
        if not (args.gate and args.who and result["real_test_set"] and result["gate"] == args.gate
                and looklog.previous_runs(args.gate, "eval:parser", look_log)):
            raise SystemExit("real test set: run S5's runner for this gate first, then pass --gate and --who")
        looklog.log_look(args.who, "breakdown:parser by multi-word name", args.gate,
                         manifest=(result["manifest"] or {}).get("path", ""), result=args.out.as_posix(), log_path=look_log)
    gold = load_gold("parser", args.gold, result["per_unit"]["ids"])
    cfg = result["provenance"]["config"]
    out = {"descriptive_only": True, "definition": has_multiword_name.__doc__,
           "result": args.result.as_posix(),
           "groups": breakdown(result, {i: s.people for i, (s, _) in gold.items()}, cfg["B"], cfg["seed"]),
           "provenance": provenance({k: str(v) for k, v in vars(args).items()}, cfg["seed"])}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, g in out["groups"].items():
        print(k, g["n"], {n: round(v["value"], 3) for n, v in g.get("exact_match", {}).items()})
    return out


if __name__ == "__main__":
    main()
