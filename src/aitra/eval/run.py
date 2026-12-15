"""Eval runner: score predictions against labels, with bootstrap CIs and paired gains.

Examples (run from the worktree root with PYTHONPATH=src):

    python -m aitra.eval.run reader --name reader-zs-synth-dev \\
        --gold D:/AiTraData/synthetic/dev/labels \\
        --system finetuned=D:/AiTraData/synthetic/dev/pred/ft --baseline zeroshot=D:/.../pred/zs

    # real test set (ADR-0003): gate, who and manifest are required; the run is logged and
    # refused if this gate and component were already scored
    python -m aitra.eval.run reader --name gate2-reader --gate gate2 --who "S1+S5" \\
        --manifest results/test-set/manifest-A.json --gold D:/AiTraData/real/labels \\
        --system finetuned=D:/AiTraData/real/predictions/gate2/ft \\
        --baseline zeroshot=D:/AiTraData/real/predictions/gate2/zs \\
        --baseline ocr_regex=D:/AiTraData/real/predictions/gate2/ocr

Gold formats
  reader : folder of aitra-label/1 files, or JSONL lines {"id", "receipt"}
  parser : folder of aitra-label/1 files (quantities from the receipt), JSONL lines
           {"id", "split", "quantities" | "items" | "n_items"} (missing quantities = 1), or the
           Gate 3 TSV (id, items, sentence, label; quantity from an "xN" suffix, else 1)
  e2e    : folder of aitra-label/1 files (gold amounts = aitra.calc.split(receipt, split) with the
           default rounding policy, ADR-0003 section 7), or folder/JSONL of
           {"id", "amounts": {person: vnd}} or SplitResult-like {"shares": [...]}
Prediction formats: folder of <id>.json or JSONL lines {"id", ...}; a missing or invalid
prediction counts as a failure. e2e predictions may carry "latency_s".

Sources (ADR-0003 1a): when units carry a source (own/friend/web; from the manifest, the label's
"source" or a JSONL "source" key), every metric is also reported per source under "by_source".
The pass rule is decided on all units pooled; a source with fewer than 10 units is descriptive only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from aitra.eval import bootstrap as bs
from aitra.eval.labels import LabelRecord, read_records, sentence_writer
from aitra.eval.looklog import LOOK_LOG, is_real_path, log_look, previous_runs
from aitra.eval.manifest import load_manifest, paths_in, verify_manifest
from aitra.eval.metrics import (
    ITEM_KEYS,
    UNITS_TOL,
    NonCanonical,
    canon_person,
    canonical_split,
    parse_amounts,
    parse_receipt,
    parse_split,
    score_bill,
    score_receipt,
    score_split,
)
from aitra.paths import REAL_DIR, REPO_ROOT, RESULTS_DIR
from aitra.provenance import provenance

RESULT_FORMAT = "aitra-eval/1"
SPEAKER = canon_person("Tôi")  # how gold labels write the person typing (ADR-0003 section 7)
DESCRIPTIVE_MIN_N = 10  # per-source numbers on fewer units are descriptive only (ADR-0003 1a)


@dataclass
class MetricDef:
    name: str
    fn: Callable[[list[str]], bs.Metric]  # columns -> metric
    higher_is_better: bool = True


def _c(cols: list[str], name: str) -> int:
    return cols.index(name)


def _metric_defs(component: str) -> tuple[str, list[MetricDef]]:
    if component == "reader":
        defs = []
        for key in ITEM_KEYS:
            defs.append(MetricDef(f"item_f1_{key}", lambda c, k=key: bs.micro_f1(
                _c(c, f"{k}_tp"), _c(c, f"{k}_pred"), _c(c, f"{k}_gold"))))
        defs += [
            MetricDef("item_precision_strict", lambda c: bs.ratio(_c(c, "strict_tp"), _c(c, "strict_pred"))),
            MetricDef("item_recall_strict", lambda c: bs.ratio(_c(c, "strict_tp"), _c(c, "strict_gold"))),
            MetricDef("total_match_rate", lambda c: bs.mean(_c(c, "total_match"))),
            MetricDef("unit_price_acc", lambda c: bs.ratio(_c(c, "unit_price_ok"), _c(c, "unit_price_n"))),
            MetricDef("parse_fail_rate", lambda c: bs.mean(_c(c, "parse_fail")), higher_is_better=False),
        ]
        return "item_f1_strict", defs
    if component == "parser":
        return "exact_match", [
            MetricDef("exact_match", lambda c: bs.mean(_c(c, "exact"))),
            MetricDef("item_assignment_acc", lambda c: bs.ratio(_c(c, "items_ok"), _c(c, "items_n"))),
            MetricDef("people_acc", lambda c: bs.mean(_c(c, "people_ok"))),
            MetricDef("treats_acc", lambda c: bs.mean(_c(c, "treats_ok"))),
            MetricDef("parse_fail_rate", lambda c: bs.mean(_c(c, "parse_fail")), higher_is_better=False),
        ]
    if component == "e2e":
        return "bills_all_within_1000", [
            MetricDef("bills_all_within_1000", lambda c: bs.mean(_c(c, "bill_ok"))),
            MetricDef("persons_within_1000", lambda c: bs.ratio(_c(c, "persons_within"), _c(c, "gold_persons_n"))),
            MetricDef("mean_abs_err_per_person_vnd", lambda c: bs.ratio(_c(c, "abs_err_sum"), _c(c, "persons_n")),
                      higher_is_better=False),
            MetricDef("fail_rate", lambda c: bs.mean(_c(c, "fail")), higher_is_better=False),
        ]
    raise ValueError(component)


# --------------------------------------------------------------------------------------------
# Loading gold
# --------------------------------------------------------------------------------------------


def calculator_info() -> dict[str, str]:
    """Which calculator and rounding policy produced e2e gold amounts (recorded in provenance)."""
    import aitra.calc as calc

    calc_file = Path(calc.__file__)
    try:
        last = subprocess.run(["git", "log", "-1", "--format=%H", "--", calc_file.name],
                              cwd=calc_file.parent, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        last = ""
    return {"calculator": "aitra.calc.split", "rounding": calc.DEFAULT_ROUNDING,
            "calc_last_commit": last, "calc_sha256": hashlib.sha256(calc_file.read_bytes()).hexdigest()}


def gold_amounts(i: str, lab: LabelRecord) -> dict[str, int]:
    """e2e gold for one label: the calculator's default policy on the gold receipt and split."""
    from aitra.calc import split

    if lab.receipt is None or lab.split is None:
        raise SystemExit(f"gold {i}: label has no receipt or split")
    try:
        result = split(lab.receipt, lab.split)
    except ValueError as e:  # SplitError included: a labeling error, stop the run
        raise SystemExit(f"gold {i}: the calculator rejects the label: {e}") from e
    amounts = parse_amounts(result.model_dump())
    assert amounts is not None
    return amounts


def load_gold(component: str, path: Path, ids: list[str] | None,
              sources: dict[str, str | None] | None = None, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """id -> gold object: Receipt (reader), (SplitInstruction, quantities) (parser), amounts (e2e).

    If ``sources`` is a dict, it is filled with id -> source (own/friend/web) where the gold carries one.
    If ``meta`` is a dict and e2e gold is computed from labels, ``meta["e2e_gold"]`` gets the
    calculator info, and ``meta["e2e_left_out_no_sentence"]`` the ids of bills left out because
    their label has no sentence or split (the e2e eval uses only bills with both).
    ``meta["e2e_sentence_by"]`` maps each scored bill to author/ai as its label says.
    """
    sources = {} if sources is None else sources
    meta = {} if meta is None else meta
    if component == "parser" and Path(path).suffix.lower() == ".tsv":
        out = load_sentences_tsv(path)
        if ids is not None:
            out = {i: out[i] for i in ids}
        return _check_parser_gold(out)
    raw = read_records(path)
    if ids is not None:
        missing = [i for i in ids if i not in raw]
        if missing:
            raise SystemExit(f"{len(missing)} manifest ids have no gold record in {path}")
        raw = {i: raw[i] for i in ids}
    out: dict[str, Any] = {}
    for i, rec in raw.items():
        if isinstance(rec, dict) and "label_format" in rec:
            lab = LabelRecord.model_validate(rec)
            if lab.exclude:
                continue
            sources[i] = lab.source
            if component == "e2e":
                if lab.receipt is not None and (lab.split is None or not lab.sentence):
                    # the e2e eval uses only bills with a sentence and split; n is reported (ADR-0003 section 7)
                    meta.setdefault("e2e_left_out_no_sentence", []).append(i)
                    sources.pop(i, None)
                    continue
                out[i] = gold_amounts(i, lab)
                meta.setdefault("e2e_sentence_by", {})[i] = lab.sentence_by
                meta.setdefault("e2e_gold", calculator_info())
            elif component == "reader":
                if lab.receipt is None:
                    raise SystemExit(f"gold {i}: label has no receipt")
                out[i] = lab.receipt
            else:
                if lab.receipt is None or lab.split is None:
                    raise SystemExit(f"gold {i}: label has no receipt or split")
                out[i] = (lab.split, [it.quantity for it in lab.receipt.items])
            continue
        if isinstance(rec, dict) and rec.get("source") is not None:
            sources[i] = str(rec["source"])
        if component == "reader":
            r = parse_receipt(rec)
            if r is None:
                raise SystemExit(f"gold {i}: invalid receipt")
            out[i] = r
        elif component == "parser":
            s = parse_split(rec)
            q = rec.get("quantities") or [1.0] * int(rec.get("n_items", len(rec.get("items") or [])))
            if s is None or not q:
                raise SystemExit(f"gold {i}: needs a valid split and quantities/items/n_items")
            out[i] = (s, q)
        else:
            a = parse_amounts(rec)
            if a is None:
                raise SystemExit(f"gold {i}: needs amounts or shares")
            out[i] = a
    if not out:
        raise SystemExit(f"no gold units found in {path}")
    return _check_parser_gold(out) if component == "parser" else out


def load_sentences_tsv(path: Path) -> dict[str, Any]:
    """Gate 3 sentences: S3's TSV loader and label format (one parser of that format, not two).

    Quantities (ADR-0003 amendment 2026-12-08): a line written with an ``xN`` suffix
    ("Bia Tiger x5") has quantity N, a line without one has quantity 1 (the schema default and
    what S3's loader and ``format_input`` use). Gold and prediction are resolved with the same
    quantities, and the parser under test sees the same lines.
    """
    try:
        from aitra.data.splits.labeled_tsv import load_labeled_tsv
    except ImportError as e:  # S3's branch not merged yet
        raise SystemExit("reading the Gate 3 TSV needs aitra.data.splits.labeled_tsv (S3)") from e
    try:
        rows = load_labeled_tsv(path)
    except ValueError:  # LabelError included; its text may quote names, so it is not shown
        raise SystemExit("the Gate 3 TSV does not load; Phuoc runs `python -m aitra.data.splits.labeled_tsv "
                         "<file>` to see why") from None
    return {r.id: (r.label, list(r.quantities)) for r in rows}


def check_sentences_tsv(path: Path, detail: bool = False) -> tuple[int, list[tuple[str, str]]]:
    """Load every row through the official path (S3's row parser, then ``canonical_split``).

    Returns (rows, problems) with problems as (row id or line number, reason). By default a
    reason is a fixed phrase or the canonical-form error and never quotes the sentence, items or
    names: ``hash_test_set.py --batch S`` uses it, and a Claude session reads that output.
    ``detail=True`` adds the label parser's own message (it may quote label text such as names);
    only Phuoc's checker, ``python -m aitra.data.splits.labeled_tsv <file>``, passes it.
    """
    from aitra.data.splits import labeled_tsv as lt
    from aitra.data.splits.label_dsl import parse_label

    rows, problems, seen = 0, [], set()
    try:
        all_rows = list(lt._rows(path))  # S3's reader (also used by its own checker); checks the header
    except lt.LabelError:
        return 0, [("header", "header must be: id, items, sentence, label")]
    for lineno, row in all_rows:
        rows += 1
        rid = row[0].strip() if row and row[0].strip() else f"line {lineno}"
        try:
            ls = lt._parse_row(row)
        except (lt.LabelError, ValueError) as e:
            problems.append((rid, f"label or items cannot be parsed: {e}" if detail else
                             "label or items cannot be parsed; run `python -m aitra.data.splits.labeled_tsv "
                             "<file>` for details"))
            continue
        if ls.id in seen:
            problems.append((rid, "duplicate id"))
        seen.add(ls.id)
        try:
            canonical_split(ls.label, ls.quantities)
        except NonCanonical as e:
            problems.append((rid, f"not resolvable: {e}"))
        # S3's converter turns a count that covers the line into a plain assignment, so
        # "1=X:2" on a line without xN silently means the whole line. With infinite quantities
        # every count stays a raw count (units); one person counted above the line's quantity is
        # a forgotten xN. Several people's counts above it stay relative weights (S3's policy).
        raw = parse_label(row[3].strip(), len(ls.items), [math.inf] * len(ls.items))
        for asg in raw.assignments:
            q = ls.quantities[asg.item]
            if asg.units is not None and len(asg.people) == 1 and sum(asg.units) > q + UNITS_TOL:
                problems.append((rid, f"item {asg.item + 1}: one person counted {sum(asg.units):g} on a line "
                                      f"of quantity {q:g}; write the quantity as xN in the items column"))
    return rows, problems


def _check_parser_gold(gold: dict[str, Any]) -> dict[str, Any]:
    """Every gold instruction must resolve; a gold label that does not is a labeling error."""
    for i, (split, q) in gold.items():
        try:
            canonical_split(split, q)
        except NonCanonical as e:
            raise SystemExit(f"gold {i}: {e}") from e
    if not gold:
        raise SystemExit("no gold units found")
    return gold


# --------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------


def score_system(component: str, gold: dict[str, Any], pred_path: Path) -> dict[str, Any]:
    preds = read_records(pred_path)
    rows, extras, latency, missing = [], [], [], []
    for i, g in gold.items():
        rec = preds.get(i)
        missing.append(rec is None)
        if component == "reader":
            row = score_receipt(parse_receipt(rec), g)
        elif component == "parser":
            split, q = g
            row = score_split(parse_split(rec), split, q)
        else:
            row = score_bill(parse_amounts(rec), g)
            extras.append(row.pop("_errors"))
            lat = rec.get("latency_s") if isinstance(rec, dict) else None
            latency.append(float(lat) if isinstance(lat, (int, float)) else np.nan)
        rows.append(row)
    cols = list(rows[0])
    return {
        "cols": cols,
        "stats": np.array([[r[c] for c in cols] for r in rows], dtype=float),
        "missing": np.array(missing, dtype=bool),
        "missing_predictions": int(sum(missing)),
        "person_errors": extras,  # e2e: one list of per-person errors per unit
        "latency": np.array(latency, dtype=float),
    }


def summarize(component: str, scored: dict[str, Any], B: int, seed: int) -> dict[str, Any]:
    _, defs = _metric_defs(component)
    out = {d.name: {**bs.bootstrap_ci(scored["stats"], d.fn(scored["cols"]), B, seed).as_dict(),
                    "higher_is_better": d.higher_is_better} for d in defs}
    if component == "e2e":
        errors = [e for unit in scored["person_errors"] for e in unit]
        if errors:
            out["median_abs_err_per_person_vnd"] = {"value": float(np.median(errors)),
                                                    "higher_is_better": False, "ci": "not bootstrapped"}
        lat = scored["latency"]
        if len(lat) and not np.isnan(lat).any():
            col = lat[:, None]
            for name, m in (("latency_median_s", bs.median(0)), ("latency_p90_s", bs.quantile(0, 0.9)),
                            ("latency_mean_s", bs.mean(0))):
                out[name] = {**bs.bootstrap_ci(col, m, B, seed).as_dict(), "higher_is_better": False}
        elif len(lat):
            out["latency_note"] = f"{int(np.isnan(lat).sum())} bills without latency_s; latency not reported"
    return out


def subset(scored: dict[str, Any], idx: np.ndarray) -> dict[str, Any]:
    """The same scores restricted to units ``idx`` (rows in gold order)."""
    return {
        "cols": scored["cols"],
        "stats": scored["stats"][idx],
        "missing": scored["missing"][idx],
        "missing_predictions": int(scored["missing"][idx].sum()),
        "person_errors": [scored["person_errors"][i] for i in idx] if scored["person_errors"] else [],
        "latency": scored["latency"][idx] if len(scored["latency"]) else scored["latency"],
    }


def by_source(component: str, scored: dict[str, dict], sources: list[str | None], sys_name: str,
              baselines: list[str], B: int, seed: int) -> dict[str, Any]:
    """Every metric per source, with its own bootstrap CI (ADR-0003 1a). Units without a source
    are grouped as "unknown". Gains are shown per source but never decide a gate."""
    primary, _ = _metric_defs(component)
    labels = np.array([s or "unknown" for s in sources])
    out = {}
    for src in sorted(set(labels)):
        idx = np.flatnonzero(labels == src)
        sub = {n: subset(s, idx) for n, s in scored.items()}
        g = {f"{sys_name} - {b}": gains(component, sub[sys_name], sub[b], B, seed) for b in baselines}
        out[src] = {
            "n_units": int(len(idx)),
            "descriptive_only": bool(len(idx) < DESCRIPTIVE_MIN_N),
            "systems": {n: summarize(component, s, B, seed) for n, s in sub.items()},
            "missing_predictions": {n: s["missing_predictions"] for n, s in sub.items()},
            "gains": g,
            "gain_ci_low_above_0": {b: g[f"{sys_name} - {b}"][primary]["ci_low"] > 0 for b in baselines},
        }
    return out


def gains(component: str, sys_scored: dict, base_scored: dict, B: int, seed: int) -> dict[str, Any]:
    _, defs = _metric_defs(component)
    return {d.name: {**bs.paired_gain_ci(sys_scored["stats"], base_scored["stats"], d.fn(sys_scored["cols"]),
                                         B, seed).as_dict(), "higher_is_better": d.higher_is_better}
            for d in defs}


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def _named(values: list[str], flag: str) -> list[tuple[str, Path]]:
    out = []
    for v in values:
        if "=" not in v:
            raise SystemExit(f"{flag} expects NAME=PATH, got {v!r}")
        name, path = v.split("=", 1)
        out.append((name.strip(), Path(path)))
    return out


def _relpath(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


def missing_predict_looks(component: str, gate: str, names: Sequence[str], look_log: Path) -> list[str]:
    """Names with no look-log row ``predict:<component> <name>`` for ``gate`` (ADR-0003 section 5)."""
    logged = {tuple(r["what"].split()[:2]) for r in previous_runs(gate, f"predict:{component} ", look_log)}
    return [n for n in names if (f"predict:{component}", n) not in logged]


def main(argv: list[str] | None = None, look_log: Path = LOOK_LOG, real_dir: Path = REAL_DIR) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("component", choices=["reader", "parser", "e2e"])
    ap.add_argument("--name", required=True, help="experiment name; default output results/<name>/<component>.json")
    ap.add_argument("--gold", required=True, type=Path)
    ap.add_argument("--system", required=True, help="candidate system NAME=PATH")
    ap.add_argument("--baseline", action="append", default=[], help="baseline NAME=PATH (repeatable)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--B", type=int, default=bs.B_DEFAULT)
    ap.add_argument("--seed", type=int, default=bs.SEED_DEFAULT)
    real = ap.add_argument_group("real test set (ADR-0003)")
    real.add_argument("--gate", help="e.g. gate2, gate3, e2e")
    real.add_argument("--who", help="who runs it, e.g. 'S1+S5'")
    real.add_argument("--manifest", type=Path, help="results/test-set/manifest-<batch>.json")
    real.add_argument("--rerun-reason", help="only for a crash or wrong path before any metric was seen")
    real.add_argument("--look-log", type=Path, help="look log CSV (default results/test-set-looks.csv; "
                                                   "a dry run on fake data points it elsewhere)")
    real.add_argument("--require-predict-looks", action="store_true",
                      help="refuse unless the look log has a 'predict:<component> <name>' row for this gate for "
                           "every system and baseline (for prediction scripts that do not log themselves)")
    args = ap.parse_args(argv)
    look_log = args.look_log or look_log

    (sys_name, sys_path), = _named([args.system], "--system")
    baselines = _named(args.baseline, "--baseline")
    inputs = [args.gold, sys_path] + [p for _, p in baselines]
    out_path = args.out or RESULTS_DIR / args.name / f"{args.component}.json"

    is_real = args.manifest is not None or any(is_real_path(p, real_dir) for p in inputs)
    manifest_info, ids, manifest_sources, manifest_sentence_by = None, None, {}, {}
    manifest_checked_by: dict[str, str | None] = {}
    if is_real:
        if not (args.gate and args.who and args.manifest):
            raise SystemExit("real test set: --gate, --who and --manifest are required (ADR-0003)")
        tag = f"eval:{args.component}"
        prev = previous_runs(args.gate, tag, look_log)
        if prev and not args.rerun_reason:
            raise SystemExit(f"{args.gate} {args.component} was already scored on {prev[-1]['date_utc']}; "
                             "the real set is run once per gate (use --rerun-reason only after a crash)")
        if out_path.exists():
            raise SystemExit(f"{out_path} exists; real-set results are never overwritten")
        if args.require_predict_looks:
            missing = missing_predict_looks(args.component, args.gate, [sys_name] + [n for n, _ in baselines],
                                            look_log)
            if missing:
                raise SystemExit(
                    f"look log {look_log} has no row 'predict:{args.component} <name>' for {args.gate} for: "
                    f"{', '.join(missing)}. Each prediction run on the real set is logged before it starts "
                    "(python -m aitra.eval.looklog). If a run was not logged, add its row now with "
                    "--result 'logged late' and tell the coordinator; nothing was scored.")
        manifest = load_manifest(args.manifest)
        problems = verify_manifest(manifest)
        if problems:
            raise SystemExit(f"manifest check failed ({len(problems)} problems), first: {problems[0]}")
        manifest_info = {"path": _relpath(args.manifest), "batch": manifest["batch"],
                         "list_sha256": manifest["list_sha256"]}
        manifest_sources = manifest.get("sources") or {}
        manifest_sentence_by = manifest.get("sentence_by") or {}
        manifest_checked_by = manifest.get("checked_by") or {}
        gold_rel = None
        try:
            gold_rel = args.gold.resolve().relative_to(Path(manifest["root"]).resolve()).as_posix()
        except ValueError:
            pass
        ids = None if (args.gold.is_file() and gold_rel in paths_in(manifest)) else manifest["ids"]
        what = f"{tag} system={sys_name} baselines={','.join(n for n, _ in baselines) or '-'}"
        if args.rerun_reason:
            what += f" RERUN: {args.rerun_reason}"
        log_look(args.who, what, args.gate, manifest=manifest_info["path"], result=_relpath(out_path),
                 log_path=look_log)

    gold_sources: dict[str, str | None] = {}
    gold_meta: dict[str, Any] = {}
    gold = load_gold(args.component, args.gold, ids, gold_sources, gold_meta)
    sources = [manifest_sources.get(i) or gold_sources.get(i) for i in gold]
    label_sentence_by = gold_meta.pop("e2e_sentence_by", None)
    sentence_by = None if label_sentence_by is None else [
        manifest_sentence_by.get(i) or label_sentence_by.get(i) or "unknown" for i in gold]
    if args.component == "parser" and any(writers := [sentence_writer(i) for i in gold]):
        sentence_by = [w or "unknown" for w in writers]  # Gate 3: the id prefix says who wrote the row
    checked_by = [manifest_checked_by.get(i) or "unknown" for i in gold] if manifest_checked_by else None
    primary, _ = _metric_defs(args.component)
    scored = {sys_name: score_system(args.component, gold, sys_path)}
    for name, path in baselines:
        scored[name] = score_system(args.component, gold, path)

    result: dict[str, Any] = {
        "result_format": RESULT_FORMAT,
        "name": args.name,
        "component": args.component,
        "gate": args.gate,
        "real_test_set": is_real,
        "manifest": manifest_info,
        "n_units": len(gold),
        **({"left_out_no_sentence": len(gold_meta["e2e_left_out_no_sentence"])}
           if "e2e_left_out_no_sentence" in gold_meta else {}),
        # who wrote the split sentences: counts only (ADR-0003, amendment 2026-12-13d)
        **({"sentences_by": dict(Counter(sentence_by))} if sentence_by else {}),
        # gold labels checked by the author / accepted on two matching AI readings (2026-12-13e)
        **({"labels_checked_by": dict(Counter(checked_by))} if checked_by else {}),
        "primary_metric": primary,
        "candidate": sys_name,
        "systems": {n: summarize(args.component, s, args.B, args.seed) for n, s in scored.items()},
        "missing_predictions": {n: s["missing_predictions"] for n, s in scored.items()},
        "gains": {},
        "pass_rule": f"95% paired-bootstrap CI lower bound of ({sys_name} - baseline) on {primary} > 0, "
                     "all units pooled (per-source numbers are reported, never decide)",
        "pass_rule_met": {},
        # ids and numbers only: no item names, merchants, sentences or person names (ADR-0003 section 6)
        "per_unit": {"ids": list(gold), **{n: {"cols": s["cols"], "rows": s["stats"].tolist()}
                                           for n, s in scored.items()}},
    }
    if sentence_by:
        result["per_unit"]["sentence_by"] = sentence_by
    if checked_by:
        result["per_unit"]["checked_by"] = checked_by
    if any(sources):
        result["per_unit"]["source"] = sources
        result["by_source"] = by_source(args.component, scored, sources, sys_name,
                                        [n for n, _ in baselines], args.B, args.seed)
    if args.component == "parser" and sentence_by and "author" in sentence_by:
        # reported next to the pooled number, never decides the gate (ADR-0003, 2026-12-13f)
        result["by_sentence_writer"] = by_source(args.component, scored, sentence_by, sys_name,
                                                 [n for n, _ in baselines], args.B, args.seed)
    if args.component == "parser":
        speaker = ["speaker" if SPEAKER in map(canon_person, split.people) else "no_speaker" for split, _ in gold.values()]
        if "speaker" in speaker:  # descriptive, never decides a gate (ADR-0003, 2026-12-14d)
            parts = by_source(args.component, scored, speaker, sys_name, [n for n, _ in baselines], args.B, args.seed)
            result["by_speaker"] = {k: {**v, "descriptive_only": True} for k, v in parts.items()}
    for name, _ in baselines:
        g = gains(args.component, scored[sys_name], scored[name], args.B, args.seed)
        result["gains"][f"{sys_name} - {name}"] = g
        result["pass_rule_met"][name] = g[primary]["ci_low"] > 0
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(gold_meta)  # e2e: calculator, rounding policy and calc commit (ADR-0003 section 7)
    result["provenance"] = provenance(config, args.seed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_summary(result, out_path)
    return result


def _print_summary(result: dict, out_path: Path) -> None:
    p = result["primary_metric"]
    print(f"{result['component']} n={result['n_units']} -> {out_path}")
    if "left_out_no_sentence" in result:
        print(f"  left out (no sentence/split in the label): {result['left_out_no_sentence']} bills")
    if "labels_checked_by" in result:
        by = result["labels_checked_by"]
        print(f"  gold labels: {by.get('author', 0)} checked by the author, {by.get('ai-checked', 0)} accepted on "
              "two matching AI readings" + (f", {by['unknown']} unknown" if by.get("unknown") else ""))
    if "sentences_by" in result:
        by = result["sentences_by"]
        print(f"  sentences: {by.get('author', 0)} written by the author, {by.get('ai', 0)} AI-drafted"
              + (f", {by['unknown']} unknown" if by.get("unknown") else ""))
    for name, m in result["systems"].items():
        v = m[p]
        print(f"  {name:>14}: {p} = {v['value']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]")
    for name, g in result["gains"].items():
        v = g[p]
        print(f"  {name:>14}: gain = {v['value']:+.3f} [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]")
    for name, ok in result["pass_rule_met"].items():
        print(f"  pass rule vs {name}: {'met' if ok else 'NOT met'}")
    parts = [*result.get("by_source", {}).items(),
             *((f"sentences by {who}", part) for who, part in result.get("by_sentence_writer", {}).items()),
             *(({"speaker": "gold has Tôi", "no_speaker": "gold has no Tôi"}[k], part)
               for k, part in result.get("by_speaker", {}).items())]
    for src, part in parts:
        note = " (descriptive only)" if part["descriptive_only"] else ""
        for name, m in part["systems"].items():
            v = m[p]
            print(f"  [{src} n={part['n_units']}{note}] {name}: {p} = {v['value']:.3f} "
                  f"[{v['ci_low']:.3f}, {v['ci_high']:.3f}]")


if __name__ == "__main__":
    main(sys.argv[1:])
