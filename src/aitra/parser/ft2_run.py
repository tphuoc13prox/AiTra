"""The steps of the FT-2 run around training and prediction (parser-ft-plan.md, 2026-12-14c to 14e). CPU only.

    PYTHONPATH=src python -m aitra.parser.ft2_run data       # final train file from the two audits, prints its SHA-256
    PYTHONPATH=src python -m aitra.parser.ft2_run check --train-sha256 <sha>
    PYTHONPATH=src python -m aitra.parser.ft2_run epochs|status|select|decide ...     # called by scripts/ft2.ps1

The selection rule is closed: the numbers below come from the plan and are not options.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aitra.data.splits.clean import CLEAN_DIR
from aitra.eval import bootstrap as bs
from aitra.eval.manifest import sha256_file
from aitra.eval.metrics import score_split
from aitra.parser.ft_data import FILES, SPLITS_DIR, pair_from_record
from aitra.parser.probe_report import _rate, _read, instruction
from aitra.parser.train import RUNS_DIR
from aitra.paths import RESULTS_DIR
from aitra.provenance import provenance

PROPOSED, FINAL = CLEAN_DIR / "ft2", CLEAN_DIR / "ft2-final"
AUDITS = RESULTS_DIR / "split-data-gen"
FT1_PRED = {"dev": "ft1-ep2-dev", "dev_unseen": "ft1-dev_unseen", "speaker": "ft1-speaker", "shared": "ft1-shared"}
PART = {"named": "shared", "bare": "shared", "fixed": "repaired"}
NO_HARM, SHARED_MIN, SPEAKER_MIN = -0.02, 0.30, 0.10  # 14c, 14c, 14d


# ---- data --------------------------------------------------------------------------------------


def parts_of(rec: dict) -> set[str]:
    """The audited parts a training pair depends on: its own and, for a speaker version, the one it was made from."""
    made_from = {PART[t] for t in rec["id"].split("#")[1:] if t in PART}
    return {rec["part"]} | made_from


def removals(second: dict, sample: dict, extra: dict) -> dict:
    """What the two audits remove. ``second`` and ``extra`` are the audit summaries, ``sample`` the 50 drawn pairs."""
    for name, a, n in (("second", second, 50), ("extra", extra, 20)):
        if a["n_marked"] != a["n_sampled"] or a["n_sampled"] != n:
            raise SystemExit(f"the {name} audit is not finished: {a['n_marked']} of {n} marked")
    if not second["passed"]:
        raise SystemExit(f"the second audit failed ({second['right']} of 50): no FT-2 (plan 2026-12-14e)")
    if set(second["marks"]) != {s["id"] for s in sample["sample"]}:
        raise SystemExit("the second audit does not belong to this sample")
    by_line = defaultdict(list)
    for s in sample["sample"]:
        if s["source"] == "template":
            by_line[s["patterns"][0]].append(second["marks"][s["id"]])
    lines = sorted(p for p, ok in by_line.items() if len(ok) >= 2 and not any(ok))
    wrong = {k: v["marked"] - v["right"] for k, v in extra["right_by_source"].items()}
    parts = sorted(k for k, n in wrong.items() if n >= 2)
    if not parts and sum(wrong.values()) > 2:
        parts = ["repaired"]
    templates = sorted({i.split("-")[0] for a in (second, extra) for i, ok in a["marks"].items() if not ok})
    return {"seed_lines": lines, "parts": parts, "templates": templates, "worth_running": not {"speaker", "shared"} & set(parts)}


def keep(rec: dict, out: dict) -> bool:
    return not (rec["seed_ids"][0] in out["seed_lines"] or rec["template"] in out["templates"] or parts_of(rec) & set(out["parts"]))


def _load(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"{path} does not exist: the audit is not finished")
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_data(args) -> None:
    out = removals(_load(args.second), _load(CLEAN_DIR / "audit-d2b-sample.json"), _load(args.extra))
    rows = list(_read(PROPOSED / "pairs_train.jsonl").values())
    kept = [r for r in rows if keep(r, out)]
    args.out.mkdir(parents=True, exist_ok=True)
    train = args.out / "pairs_train.jsonl"
    train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8", newline="\n")
    ids = {s: sorted(i for i, r in _read(CLEAN_DIR / f"pairs_{s}.jsonl").items() if r["seed_ids"][0] not in out["seed_lines"])
           for s in ("dev", "dev_unseen")}
    count = lambda rs: dict(Counter(r["part"] for r in rs))  # noqa: E731
    doc = {"removed_by_audits": out, "before": {"n": len(rows), **count(rows)}, "after": {"n": len(kept), **count(kept)},
           "train_sha256": sha256_file(train), "eval_ids": ids,
           "provenance": provenance({"proposed_sha256": sha256_file(PROPOSED / "pairs_train.jsonl"), **out}, 0)}
    (args.out / "summary.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in doc.items() if k not in ("eval_ids", "provenance")}, ensure_ascii=False, indent=1))
    if not out["worth_running"]:
        print("FT-2 must not run: the speaker or shared part failed its audit (plan 2026-12-14e)")


def cmd_check(args) -> None:
    doc = _load(args.data / "summary.json")
    got = sha256_file(args.data / "pairs_train.jsonl")
    if not (got == doc["train_sha256"] == args.train_sha256.lower()):
        raise SystemExit(f"train file has SHA-256 {got}, summary {doc['train_sha256']}, asked for {args.train_sha256}")
    if not doc["removed_by_audits"]["worth_running"]:
        raise SystemExit("the speaker or shared part failed its audit: FT-2 must not run")
    missing = [n for n in FT1_PRED.values() if not (SPLITS_DIR / "pred" / f"{n}.jsonl").is_file()]
    if missing:
        raise SystemExit(f"FT-1 predictions missing: {missing}")
    print(f"train file ok: {doc['after']['n']} pairs, {got[:12]}")


# ---- checkpoints and predictions ---------------------------------------------------------------


def epoch_ends(run: str) -> dict[int, Path]:
    """Epoch-end checkpoints of a run by epoch number (1, 2); all must come from the same settings."""
    found, hashes = {}, set()
    for p in sorted((RUNS_DIR / run).glob("step-*")):
        st = json.loads((p / "state.json").read_text(encoding="utf-8"))
        hashes.add(st["config_hash"])
        if st["epoch_end"]:
            found[st["epoch"] + 1] = p
    if len(hashes) > 1:
        raise SystemExit(f"{run}: checkpoints of different settings")
    return found


def cmd_epochs(args) -> None:
    ends = epoch_ends(args.run)
    if set(ends) != {1, 2}:
        print(f"training is not finished: epoch ends {sorted(ends)}")
        raise SystemExit(1)
    print(ends[args.epoch])


def cmd_status(args) -> None:
    """Exit 0: predictions complete for this adapter; 1: missing or partial (run or resume); 3: another adapter's."""
    meta = args.out.with_suffix(".meta.json")
    if not meta.is_file():
        print(f"{args.out.name}: {'partial' if args.out.is_file() else 'not started'}")
        raise SystemExit(1)
    m = json.loads(meta.read_text(encoding="utf-8"))
    if Path(m["adapter"]) != Path(args.adapter):
        print(f"{args.out.name}: made with {m['adapter']}, not {args.adapter}")
        raise SystemExit(3)
    if m["done"] != m["n"]:
        print(f"{args.out.name}: {m['done']} of {m['n']}")
        raise SystemExit(1)
    print(f"{args.out.name}: complete, {m['n']} sentences")


# ---- selection and decision --------------------------------------------------------------------


def scores(split: str, pred: Path, partial: bool = False) -> tuple[dict[str, float], dict[str, dict]]:
    rows, got = _read(SPLITS_DIR / FILES[split]), _read(pred)
    if set(got) != set(rows) and not (partial and set(got) <= set(rows)):
        raise SystemExit(f"{pred}: {len(set(rows) ^ set(got))} ids differ from {split}")
    ok = {}
    for i in got:
        p = pair_from_record(rows[i])
        ok[i] = float(score_split(instruction(got[i], len(p.items)), p.truth, p.quantities)["exact"])
    return ok, rows


def choose_epoch(ep1: dict[str, float], ep2: dict[str, float], ids: list[str]) -> int:
    """Higher exact match on the cleaned dev set; a tie goes to epoch 2."""
    return 1 if sum(ep1[i] for i in ids) > sum(ep2[i] for i in ids) else 2


def _hashes(adapter: Path) -> dict[str, str]:
    return {n: sha256_file(adapter / n) for n in ("adapter_model.safetensors", "adapter_config.json")}


def cmd_select(args) -> None:
    ends = epoch_ends(args.run)
    ids = _load(args.data / "summary.json")["eval_ids"]["dev"]
    ep = {n: scores("dev", args.pred / f"ep{n}-dev.jsonl", args.partial)[0] for n in (1, 2)}
    ids = [i for i in ids if i in ep[1] and i in ep[2]]
    chosen = choose_epoch(ep[1], ep[2], ids)
    doc = {"rule": "higher exact match on cleaned dev; a tie goes to epoch 2", "n": len(ids),
           "cleaned_dev": {f"ep{n}": _rate([ep[n][i] for i in ids]) for n in (1, 2)}, "epoch": chosen,
           "checkpoint": str(ends[chosen]), "sha256": _hashes(ends[chosen]), "dry_run": args.partial,
           "provenance": provenance({"run": args.run, "pred": str(args.pred), "data": str(args.data)}, bs.SEED_DEFAULT)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(doc["checkpoint"])


def gain(new: dict[str, float], old: dict[str, float], ids: list[str], unit=lambda i: i) -> dict:
    """new - old over sentences; resampled by unit, so versions of one receipt stay together."""
    if not ids:
        return {"n": 0, "value": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    groups = defaultdict(list)
    for i in ids:
        groups[unit(i)].append(i)
    table = lambda s: np.array([[sum(s[i] for i in g), len(g)] for g in groups.values()], dtype=float)  # noqa: E731
    return {"n": len(ids), **{k: v for k, v in bs.paired_gain_ci(table(new), table(old), bs.ratio(0, 1), bs.B_DEFAULT,
                                                                bs.SEED_DEFAULT).as_dict().items() if k != "n"}}


def conditions(g: dict[str, dict]) -> dict[str, bool]:
    e = 1e-9  # -2.0 points exactly is still inside the margin
    return {"no_harm_dev": g["cleaned_dev"]["value"] >= NO_HARM - e,
            "no_harm_dev_unseen": g["cleaned_dev_unseen"]["value"] >= NO_HARM - e,
            "shared": g["shared_named_bare"]["value"] >= SHARED_MIN - e and g["shared_named_bare"]["ci_low"] > 0,
            "speaker": g["speaker"]["value"] >= SPEAKER_MIN - e and g["speaker"]["ci_low"] > 0}


def cmd_decide(args) -> None:
    sel, data = _load(args.selected), _load(args.data / "summary.json")
    clean = {s: set(v) for s, v in data["eval_ids"].items()}
    new, old, rows = {}, {}, {}
    for split, ft1 in FT1_PRED.items():
        name = f"ep{sel['epoch']}-dev" if split == "dev" else split
        new[split], rows[split] = scores(split, args.pred / f"{name}.jsonl", args.partial)
        old[split] = scores(split, SPLITS_DIR / "pred" / f"{ft1}.jsonl")[0]
    base = lambda i: re.sub(r"#.*$", "", i)  # noqa: E731
    groups = {f"cleaned_{s}": (s, [i for i in new[s] if i in clean[s]]) for s in ("dev", "dev_unseen")}
    groups |= {f"original_{s}": (s, list(new[s])) for s in ("dev", "dev_unseen")}
    ok_base = clean["dev"] | clean["dev_unseen"]
    groups["speaker"] = ("speaker", [i for i in new["speaker"] if base(i) in ok_base])
    for name, variants in (("shared_named_bare", ("named", "bare")), ("shared_control", ("control",))):
        groups[name] = ("shared", [i for i in new["shared"] if base(i) in ok_base and rows["shared"][i]["variant"] in variants])
    for w in ("tui", "mình", "tôi"):
        groups[f"speaker_{w}"] = ("speaker", [i for i in groups["speaker"][1] if rows["speaker"][i]["variant"] == w])
    table = {g: {"ft2": _rate([new[s][i] for i in ids]), "ft1": _rate([old[s][i] for i in ids]),
                 "ft2_minus_ft1": gain(new[s], old[s], ids, base)} for g, (s, ids) in groups.items()}
    met = conditions({g: v["ft2_minus_ft1"] for g, v in table.items()})
    doc = {"decision": "FT-2" if all(met.values()) else "FT-1", "conditions": met,
           "rule": {"no_harm_min": NO_HARM, "shared_min": SHARED_MIN, "speaker_min": SPEAKER_MIN, "ci_low_above_0": ["shared", "speaker"]},
           "table": table, "ft2": {k: sel[k] for k in ("checkpoint", "sha256", "epoch")}, "train_sha256": data["train_sha256"],
           "dry_run": args.partial, "provenance": provenance({"pred": str(args.pred), "data": str(args.data)}, bs.SEED_DEFAULT)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    for g, v in table.items():
        if v["ft2"]["n"]:
            d = v["ft2_minus_ft1"]
            print(f"{g:20} n={d['n']:4} FT-2 {v['ft2']['value']:.3f}  FT-1 {v['ft1']['value']:.3f}  diff {d['value']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")
    print(f"conditions {met}")
    print(f"decision by the rule: {doc['decision']}{' (DRY RUN, means nothing)' if args.partial else ''}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data")
    p.add_argument("--out", type=Path, default=FINAL)
    p.add_argument("--second", type=Path, default=AUDITS / "d2b-audit.json", help="summary of the second audit")
    p.add_argument("--extra", type=Path, default=AUDITS / "d2b-extra-audit.json", help="summary of the extra audit")
    p = sub.add_parser("check")
    p.add_argument("--train-sha256", required=True)
    p.add_argument("--data", type=Path, default=FINAL)
    p = sub.add_parser("epochs")
    p.add_argument("--run", default="ft2")
    p.add_argument("--epoch", type=int, choices=[1, 2], default=2)
    p = sub.add_parser("status")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--adapter", required=True)
    for name in ("select", "decide"):
        p = sub.add_parser(name)
        p.add_argument("--run", default="ft2")
        p.add_argument("--pred", type=Path, required=True)
        p.add_argument("--data", type=Path, default=FINAL)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--partial", action="store_true", help="dry run: predictions may cover part of a set")
        if name == "decide":
            p.add_argument("--selected", type=Path, required=True)
    args = ap.parse_args(argv)
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
