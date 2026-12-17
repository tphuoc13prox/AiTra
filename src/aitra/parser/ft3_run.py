"""The steps of the FT-3 run around training and prediction (parser-ft-plan.md, Amendment 2026-12-15 "14j"). CPU only.

    PYTHONPATH=src python -m aitra.parser.ft3_run data       # final train file from the audit of the restored pairs
    PYTHONPATH=src python -m aitra.parser.ft3_run check --train-sha256 <sha>
    PYTHONPATH=src python -m aitra.parser.ft3_run select|decide ...      # called by scripts/ft3.ps1

FT-3 is compared with FT-2, which stays the fallback. The rule is closed: the numbers below come from 14j.
On s09 and s11 sentences a prediction counts as right in either form of "X bao <dish>" (own dish or treat),
where both forms give every person the same amount.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from aitra.data.splits.clean import BAD_PATTERNS, CLEAN_DIR
from aitra.data.splits.ft3_data import AUDIT, AUDIT_PASS, BAO_LINES, OUT as PROPOSED, bao_to_treat
from aitra.eval import bootstrap as bs
from aitra.eval.manifest import sha256_file
from aitra.eval.metrics import score_split
from aitra.parser.dropped_report import rest_to_some
from aitra.parser.ft2_run import (FT1_PRED, _hashes, _load, cmd_epochs, cmd_status, epoch_ends, gain)
from aitra.parser.ft_data import FILES, SPLITS_DIR, pair_from_record
from aitra.parser.probe_report import _rate, _read, instruction
from aitra.paths import RESULTS_DIR
from aitra.provenance import provenance

FINAL = CLEAN_DIR / "ft3-final"
AUDIT_SUMMARY = RESULTS_DIR / "split-data-gen" / "ft3-restored-audit.json"
FT2_PRED = {"dev": "ft2-ep2-dev", "dev_unseen": "ft2-dev_unseen", "speaker": "ft2-speaker", "shared": "ft2-shared"}
NO_HARM, TARGET_MIN, KEEP_MIN = -0.02, 0.08, -0.03  # 14j
TARGET_REASONS = {BAD_PATTERNS["s09"], BAD_PATTERNS["s38"]}  # s11 has the same text as s09


# ---- data --------------------------------------------------------------------------------------


def removals(audit: dict) -> dict:
    """What the audit of the restored pairs removes: a part with 2 or more wrong, and every wrong pair's template."""
    if audit["n_marked"] != audit["n_sampled"] or audit["n_sampled"] != sum(AUDIT.values()):
        raise SystemExit(f"the audit is not finished: {audit['n_marked']} of {sum(AUDIT.values())} marked")
    parts = sorted(k for k, v in audit["right_by_source"].items() if v["marked"] - v["right"] > v["marked"] - AUDIT_PASS)
    templates = sorted({i.split("-")[0] for i, ok in audit["marks"].items() if not ok})
    return {"parts": parts, "templates": templates, "worth_running": not parts}


def cmd_data(args) -> None:
    out = removals(_load(args.audit))
    rows = list(_read(PROPOSED / "pairs_train.jsonl").values())
    kept = [r for r in rows if not (r["part"] in out["parts"] or (r["part"] in AUDIT and r["template"] in out["templates"]))]
    args.out.mkdir(parents=True, exist_ok=True)
    train = args.out / "pairs_train.jsonl"
    train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8", newline="\n")
    count = lambda rs: dict(Counter(r["part"] for r in rs))  # noqa: E731
    doc = {"removed_by_audit": out, "before": {"n": len(rows), **count(rows)}, "after": {"n": len(kept), **count(kept)},
           "train_sha256": sha256_file(train),
           "provenance": provenance({"proposed_sha256": sha256_file(PROPOSED / "pairs_train.jsonl"), **out}, 0)}
    (args.out / "summary.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in doc.items() if k != "provenance"}, ensure_ascii=False, indent=1))
    if not out["worth_running"]:
        print("FT-3 must not run: a restored part failed its audit (plan 14j); FT-2 stays")


def cmd_check(args) -> None:
    doc = _load(args.data / "summary.json")
    got = sha256_file(args.data / "pairs_train.jsonl")
    if not (got == doc["train_sha256"] == args.train_sha256.lower()):
        raise SystemExit(f"train file has SHA-256 {got}, summary {doc['train_sha256']}, asked for {args.train_sha256}")
    if not doc["removed_by_audit"]["worth_running"]:
        raise SystemExit("a restored part failed its audit: FT-3 must not run")
    missing = [n for n in (*FT1_PRED.values(), *FT2_PRED.values()) if not (SPLITS_DIR / "pred" / f"{n}.jsonl").is_file()]
    if missing:
        raise SystemExit(f"reference predictions missing: {missing}")
    print(f"train file ok: {doc['after']['n']} pairs, {got[:12]}")


# ---- scoring -----------------------------------------------------------------------------------


def scores(split: str, pred: Path, partial: bool = False, either: bool = True) -> tuple[dict[str, float], dict[str, dict]]:
    """Exact match per sentence; on s09/s11 the treat form of "X bao <dish>" also counts where amounts agree
    (``either=False``: the stored answer only)."""
    rows, got = _read(SPLITS_DIR / FILES[split]), _read(pred)
    if set(got) != set(rows) and not (partial and set(got) <= set(rows)):
        raise SystemExit(f"{pred}: {len(set(rows) ^ set(got))} ids differ from {split}")
    ok = {}
    for i in got:
        recs = [rows[i]]
        if either and rows[i]["seed_ids"][0] in BAO_LINES and (alt := bao_to_treat(rows[i])):
            recs.append(alt)
        pairs = [pair_from_record(r) for r in recs]
        pred_i = instruction(got[i], len(pairs[0].items))
        ok[i] = max(float(score_split(pred_i, p.truth, p.quantities)["exact"]) for p in pairs)
    return ok, rows


def _why() -> dict[str, list[str]]:
    return {i: r["why"] for i, r in _read(CLEAN_DIR / "dropped.jsonl").items()}


def target_ids(rows: dict[str, dict], why: dict[str, list[str]]) -> dict[str, list[str]]:
    """Sentences that need the two skills, kept by the filter or dropped only for s09/s11/s38's own reason."""
    clear = [i for i, r in rows.items() if set(why.get(i, [])) <= TARGET_REASONS]
    rest = [i for i in clear if rest_to_some(rows[i])]
    excl = [i for i in clear if "tru" in rows[i]["families"]]
    return {"rest": rest, "exclusion": excl, "all": sorted(set(rest) | set(excl))}


def dev_ids(rows: dict[str, dict], why: dict[str, list[str]]) -> list[str]:
    """FT-3's dev set for the epoch: kept pairs and those dropped only for s09/s38's own reason."""
    return [i for i in rows if set(why.get(i, [])) <= TARGET_REASONS]


def choose_epoch(ep1: dict[str, float], ep2: dict[str, float], ids: list[str]) -> int:
    return 1 if sum(ep1[i] for i in ids) > sum(ep2[i] for i in ids) else 2


def cmd_select(args) -> None:
    ends = epoch_ends(args.run)
    ep = {n: scores("dev", args.pred / f"ep{n}-dev.jsonl", args.partial)[0] for n in (1, 2)}
    ids = [i for i in dev_ids(_read(SPLITS_DIR / FILES["dev"]), _why()) if i in ep[1] and i in ep[2]]
    chosen = choose_epoch(ep[1], ep[2], ids)
    doc = {"rule": "higher exact match on dev without the pairs the filter dropped for other reasons; a tie goes to epoch 2",
           "n": len(ids), "dev": {f"ep{n}": _rate([ep[n][i] for i in ids]) for n in (1, 2)}, "epoch": chosen,
           "checkpoint": str(ends[chosen]), "sha256": _hashes(ends[chosen]), "dry_run": args.partial,
           "provenance": provenance({"run": args.run, "pred": str(args.pred), "data": str(args.data)}, bs.SEED_DEFAULT)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(doc["checkpoint"])


def groups(rows: dict[str, dict[str, dict]], have: dict[str, set[str]]) -> dict[str, tuple[str, list[str]]]:
    """Every group of the table: name -> (split, ids). ``have`` = ids with a prediction per split."""
    why = _why()
    clean = {s: set(_read(CLEAN_DIR / FILES[s])) for s in ("dev", "dev_unseen")}
    base = lambda i: re.sub(r"#.*$", "", i)  # noqa: E731
    g = {f"cleaned_{s}": (s, [i for i in rows[s] if i in clean[s] and i in have[s]]) for s in ("dev", "dev_unseen")}
    g |= {f"original_{s}": (s, [i for i in rows[s] if i in have[s]]) for s in ("dev", "dev_unseen")}
    for s in ("dev", "dev_unseen"):
        for k, ids in target_ids(rows[s], why).items():
            g[f"target_{k}_{s}"] = (s, [i for i in ids if i in have[s]])
    ok_base = clean["dev"] | clean["dev_unseen"]
    g["speaker"] = ("speaker", [i for i in rows["speaker"] if base(i) in ok_base and i in have["speaker"]])
    for name, variants in (("shared_named_bare", ("named", "bare")), ("shared_control", ("control",))):
        g[name] = ("shared", [i for i in rows["shared"] if base(i) in ok_base and i in have["shared"]
                              and rows["shared"][i]["variant"] in variants])
    return g


def conditions(t: dict[str, dict]) -> dict[str, bool]:
    e = 1e-9
    d = lambda g: t[g]["ft3_minus_ft2"]  # noqa: E731
    out = {f"no_harm_{g}": d(g)["value"] >= NO_HARM - e
           for g in ("cleaned_dev", "cleaned_dev_unseen", "original_dev", "original_dev_unseen")}
    out["target"] = d("target_all")["value"] >= TARGET_MIN - e and d("target_all")["ci_low"] > 0
    out |= {f"keep_{g}": d(g)["value"] >= KEEP_MIN - e for g in ("speaker", "shared_named_bare")}
    return out


def table(new: dict, refs: dict[str, dict], rows: dict) -> dict:
    """FT-3 against each reference system on every group; the target pools dev and dev_unseen."""
    have = {s: set(v) for s, v in new.items()}
    g = groups(rows, have)
    split_of = {}
    for k in ("all", "rest", "exclusion"):
        g[f"target_{k}"] = ("pooled", g[f"target_{k}_dev"][1] + g[f"target_{k}_dev_unseen"][1])
    for s in ("dev", "dev_unseen"):
        split_of |= {i: s for i in rows[s]}
    get = lambda sc, s, i: sc[split_of[i] if s == "pooled" else s][i]  # noqa: E731
    base = lambda i: re.sub(r"#.*$", "", i)  # noqa: E731
    out = {}
    for name, (s, ids) in g.items():
        out[name] = {"ft3": _rate([get(new, s, i) for i in ids]),
                     **{k: _rate([get(v, s, i) for i in ids]) for k, v in refs.items()},
                     **{f"ft3_minus_{k}": gain({i: get(new, s, i) for i in ids}, {i: get(v, s, i) for i in ids}, ids, base)
                        for k, v in refs.items()}}
    return out


def reference(names: dict[str, str]) -> dict[str, dict[str, float]]:
    return {s: scores(s, SPLITS_DIR / "pred" / f"{n}.jsonl")[0] for s, n in names.items()}


def cmd_decide(args) -> None:
    sel = _load(args.selected)
    new, rows = {}, {}
    for split in FT2_PRED:
        name = f"ep{sel['epoch']}-dev" if split == "dev" else split
        new[split], rows[split] = scores(split, args.pred / f"{name}.jsonl", args.partial)
    t = table(new, {"ft2": reference(FT2_PRED), "ft1": reference(FT1_PRED)}, rows)
    met = conditions(t)
    doc = {"decision": "FT-3" if all(met.values()) else "FT-2", "conditions": met,
           "rule": {"no_harm_min": NO_HARM, "target_min": TARGET_MIN, "keep_min": KEEP_MIN, "ci_low_above_0": ["target"],
                    "compared_with": "FT-2"},
           "table": t, "ft3": {k: sel[k] for k in ("checkpoint", "sha256", "epoch")},
           "train_sha256": _load(args.data / "summary.json")["train_sha256"], "dry_run": args.partial,
           "provenance": provenance({"pred": str(args.pred), "data": str(args.data)}, bs.SEED_DEFAULT)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    for g, v in t.items():
        if v["ft3"]["n"]:
            d = v["ft3_minus_ft2"]
            print(f"{g:28} n={d['n']:4} FT-3 {v['ft3']['value']:.3f}  FT-2 {v['ft2']['value']:.3f}  FT-1 {v['ft1']['value']:.3f}"
                  f"  FT-3 - FT-2 {d['value']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")
    print(f"conditions {met}")
    print(f"decision by the rule: {doc['decision']}{' (DRY RUN, means nothing)' if args.partial else ''}")


def report(new: dict, refs: dict[str, dict], rows: dict) -> dict:
    """Rows 14j reports without a condition: the target set on s11 alone (dev_unseen, never trained on)."""
    s11 = {k: [i for i in ids if rows["dev_unseen"][i]["seed_ids"][0] == "s11"]
           for k, ids in target_ids(rows["dev_unseen"], _why()).items()}
    base = lambda i: re.sub(r"#.*$", "", i)  # noqa: E731
    out = {}
    for k, ids in s11.items():
        sc = {"ft3": new} | refs
        out[f"s11_target_{k}"] = ({n: _rate([v[i] for i in ids]) for n, v in sc.items()}
                                  | {f"ft3_minus_{n}": gain(new, v, ids, base) for n, v in refs.items()})
    return out


def cmd_report(args) -> None:
    """After the decision: s11 alone, and the original sets scored on the stored answers only. Changes no decision."""
    sel = _load(args.selected)
    out = {}
    for either in (True, False):
        new, rows = {}, {}
        for split in ("dev", "dev_unseen"):
            name = f"ep{sel['epoch']}-dev" if split == "dev" else split
            new[split], rows[split] = scores(split, args.pred / f"{name}.jsonl", either=either)
        refs = {n: {s: scores(s, SPLITS_DIR / "pred" / f"{m[s]}.jsonl", either=either)[0] for s in ("dev", "dev_unseen")}
                for n, m in (("ft2", FT2_PRED), ("ft1", FT1_PRED))}
        base = lambda i: re.sub(r"#.*$", "", i)  # noqa: E731
        tag = "either_form" if either else "stored_only"
        for s in ("dev", "dev_unseen"):
            ids = list(rows[s])
            out[f"original_{s}_{tag}"] = ({"ft3": _rate([new[s][i] for i in ids])}
                                          | {n: _rate([v[s][i] for i in ids]) for n, v in refs.items()}
                                          | {f"ft3_minus_{n}": gain(new[s], v[s], ids, base) for n, v in refs.items()})
        if either:
            out |= report(new["dev_unseen"], {n: v["dev_unseen"] for n, v in refs.items()}, rows)
    doc = {"note": "written after the decision (plan 14m); changes nothing in it", "table": out,
           "provenance": provenance({"pred": str(args.pred), "selected": str(args.selected)}, bs.SEED_DEFAULT)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    for g, v in out.items():
        d = v["ft3_minus_ft2"]
        if not d["n"]:
            print(f"{g:34} n=   0")
            continue
        print(f"{g:34} n={d['n']:4} FT-3 {v['ft3']['value']:.3f}  FT-2 {v['ft2']['value']:.3f}  FT-1 {v['ft1']['value']:.3f}"
              f"  FT-3 - FT-2 {d['value']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data")
    p.add_argument("--out", type=Path, default=FINAL)
    p.add_argument("--audit", type=Path, default=AUDIT_SUMMARY, help="summary of the audit of the restored pairs")
    p = sub.add_parser("check")
    p.add_argument("--train-sha256", required=True)
    p.add_argument("--data", type=Path, default=FINAL)
    p = sub.add_parser("epochs")
    p.add_argument("--run", default="ft3")
    p.add_argument("--epoch", type=int, choices=[1, 2], default=2)
    p = sub.add_parser("status")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--adapter", required=True)
    for name in ("select", "decide"):
        p = sub.add_parser(name)
        p.add_argument("--run", default="ft3")
        p.add_argument("--pred", type=Path, required=True)
        p.add_argument("--data", type=Path, default=FINAL)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--partial", action="store_true", help="dry run: predictions may cover part of a set")
        if name == "decide":
            p.add_argument("--selected", type=Path, required=True)
    p = sub.add_parser("report")
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--selected", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    {"epochs": cmd_epochs, "status": cmd_status}.get(args.cmd, globals().get(f"cmd_{args.cmd}"))(args)


if __name__ == "__main__":
    main()
