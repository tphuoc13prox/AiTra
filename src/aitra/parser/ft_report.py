"""Breakdown of the FT-1 results on the synthetic splits (parser-ft-plan.md, Amendment 2026-12-13d). CPU only.

    PYTHONPATH=src python -m aitra.parser.ft_report --subsets            # gold subsets for S5's runner
    PYTHONPATH=src python -m aitra.parser.ft_report --out <report.json>  # breakdowns, checks, judge, FT-2 pool

Official scores come from S5's runner; everything here is descriptive. The output holds counts and ids only.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

from aitra.eval.metrics import score_split
from aitra.parser.ft_data import SPLITS_DIR
from aitra.parser.infer import rules_parse
from aitra.parser.names_breakdown import has_multiword_name
from aitra.provenance import provenance
from aitra.schema import LineItem, SplitInstruction

REPO = Path(__file__).resolve().parents[3]
ZS512_IDS = REPO / "results/parser-ft/zs512-ids.json"
REVIEW = REPO / "results/parser-ft/ft1-dev-unseen-error-review.json"
PARA_SHARE_MAX = 0.5  # split-data-gen Amendment 2026-12-10, per family set in train


def read(name: str, root: Path = SPLITS_DIR) -> dict[str, dict]:
    with (root / name).open(encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def multiword_name(rec: dict) -> bool:
    """A named person ("Người N" excluded) written with more than one word."""
    return has_multiword_name(rec["truth"]["people"])


def exact(split: SplitInstruction | dict | None, rec: dict) -> bool:
    s = SplitInstruction(**split) if isinstance(split, dict) else split
    return bool(score_split(s, SplitInstruction(**rec["truth"]), rec["quantities"])["exact"])


def join_names(rec: dict) -> dict:
    """The same pair with every multi-word name written as one word, in the sentence and the truth."""
    sent, truth = rec["sentence"], json.dumps(rec["truth"], ensure_ascii=False)
    for p in sorted(rec["truth"]["people"], key=len, reverse=True):
        if " " in p and not p.startswith("Người "):
            q = p.replace(" ", "")
            sent, truth = sent.replace(p, q), truth.replace(f'"{p}"', f'"{q}"')
    return {**rec, "sentence": sent, "truth": json.loads(truth)}


def lenient(raw: str, n_items: int) -> SplitInstruction | None:
    """Zero-shot output with its format mistakes forgiven: text after the JSON, the skeleton's empty
    treat, a treat that is not in a list, and weights/units that are not one number per person."""
    i = raw.find("{")
    if i < 0:
        return None
    try:
        d, _ = json.JSONDecoder().raw_decode(raw[i:])
        treats = d.get("treats") or []
        treats = [treats] if isinstance(treats, dict) else treats
        out = {"people": d.get("people"), "default_people": d.get("default_people") or None,
               "treats": [t for t in treats if t.get("payer")], "assignments": []}
        for a in d.get("assignments") or []:
            if not a.get("people"):
                continue
            for k in ("weights", "units"):
                if not (isinstance(a.get(k), list) and len(a[k]) == len(a["people"])):
                    a[k] = None
            if a["weights"] and a["units"]:
                a["weights"] = None
            out["assignments"].append(a)
        s = SplitInstruction(**out)
    except (ValueError, TypeError, AttributeError):  # JSONDecodeError and ValidationError included
        return None
    return None if any(a.item >= n_items for a in s.assignments) else s


def rate(flags: Iterable[bool]) -> dict:
    fs = list(flags)
    return {"n": len(fs), "ok": sum(fs), "rate": round(sum(fs) / len(fs), 4) if fs else None}


def breakdown(recs: dict[str, dict], ok: dict[str, bool]) -> dict:
    groups: dict[str, list[bool]] = defaultdict(list)
    for i, r in recs.items():
        fams = sorted(set(r["families"]))
        keys = [f"family:{f}" for f in fams] + [f"families_in_sentence:{len(fams)}", f"source:{r['source']}",
                "names:multi-word" if multiword_name(r) else "names:single-word"]
        for k in keys:
            groups[k].append(ok[i])
    return {k: rate(v) for k, v in sorted(groups.items())}


def cut_off(preds: dict[str, dict], limit: int, n_tokens: Callable[[str], int]) -> dict:
    """Share of outputs that reached the limit (Amendment 2026-12-13b: re-tokenized length >= limit - 2)."""
    return {"limit": limit, **rate(n_tokens(p["raw"]) >= limit - 2 for p in preds.values())}


def ft2_pool(pending: dict[str, dict], judged: dict[str, dict], train: dict[str, dict],
             held_out_templates: set[str]) -> dict:
    """What FT-2 could train on: verified, not a paraphrase of a dev/dev_unseen template, under the cap."""
    ver = [r for i, r in pending.items() if judged[i]["verified"]]
    usable = [r for r in ver if r["template"] not in held_out_templates]
    key = lambda r: "+".join(sorted(set(r["families"])))  # noqa: E731
    tpl = Counter(key(r) for r in train.values() if r["source"] == "template")
    par = Counter(key(r) for r in train.values() if r["source"] == "paraphrase")
    add, room = Counter(key(r) for r in usable), 0
    for k, n in add.items():
        limit = int(tpl[k] * PARA_SHARE_MAX / (1 - PARA_SHARE_MAX))
        room += min(n, max(0, limit - par[k]))
    fam = {}
    for f in sorted({f for r in train.values() for f in r["families"]}):
        have = [r["source"] for r in train.values() if f in r["families"]]
        fam[f] = {"train": len(have), "paraphrases_now": have.count("paraphrase"),
                  "usable_verified": sum(f in r["families"] for r in usable)}
    return {"verified": len(ver), "of_held_out_templates": len(ver) - len(usable), "usable": len(usable),
            "usable_under_cap": room, "train_now": len(train), "train_set_2": len(train) + room, "per_family": fam}


def write_subsets() -> None:
    """Gold subsets for the runner: the ZS-512 ids, and dev sentences whose names are all one word."""
    ids = json.loads(ZS512_IDS.read_text(encoding="utf-8"))
    want = {f"{s}-zs512": (s, set(ids[s]["ids"])) for s in ("dev", "dev_unseen")}
    want["dev-single-word-names"] = ("dev", {i for i, r in read("pairs_dev.jsonl").items() if not multiword_name(r)})
    for name, (split, keep) in want.items():
        rows = [json.dumps(r, ensure_ascii=False) for i, r in read(f"gold/{split}.jsonl").items() if i in keep]
        assert len(rows) == len(keep)
        (SPLITS_DIR / "gold" / f"{name}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(name, len(rows))


def report() -> dict:
    from aitra.parser.model import load_config, load_tokenizer

    cfg = load_config()
    tok = load_tokenizer(cfg)
    n_tokens = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
    recs = {s: read(f"pairs_{s}.jsonl") for s in ("dev", "dev_unseen")}
    ft_file = {"dev": "pred/ft1-ep2-dev.jsonl", "dev_unseen": "pred/ft1-dev_unseen.jsonl"}
    out: dict = {"splits": {}}
    for s, rs in recs.items():
        preds = {"ft1": read(ft_file[s]), "rules": read(f"pred/rules-{s}.jsonl"), "zs192": read(f"pred/zs-{s}.jsonl")}
        ok = {n: {i: exact(p[i]["split"], r) for i, r in rs.items()} for n, p in preds.items()}
        zs512 = read(f"pred/zs512-{s}.jsonl")
        zs = {"zs192": preds["zs192"], "zs512": zs512}
        joined = {i: join_names(r) for i, r in rs.items()}
        out["splits"][s] = {
            "exact_by_group": {n: breakdown(rs, o) for n, o in ok.items()},
            "invalid_output": {n: rate(p["split"] is None for p in q.values()) for n, q in {**preds, "zs512": zs512}.items()},
            "reached_token_limit": {"ft1": cut_off(preds["ft1"], 192, n_tokens), "zs192": cut_off(zs["zs192"], 192, n_tokens),
                                    "zs512": cut_off(zs512, 512, n_tokens)},
            "ft1_max_output_tokens": max(n_tokens(p["raw"]) for p in preds["ft1"].values()),
            "check_zero_shot_format_forgiven": {
                n: {"valid": rate(lenient(p["raw"], len(rs[i]["items"])) is not None for i, p in q.items()),
                    "exact": rate(exact(lenient(p["raw"], len(rs[i]["items"])), rs[i]) for i, p in q.items())}
                for n, q in zs.items()},
            "check_rules_names_joined": rate(
                exact(rules_parse(r["sentence"], [LineItem(name=n, quantity=q, amount=0)
                                                  for n, q in zip(r["items"], r["quantities"])]), r)
                for r in joined.values()),
        }
        if s == "dev_unseen":
            out["ft1_errors_dev_unseen"] = error_summary(rs, ok["ft1"])
    pending, judged = read("pending.jsonl"), read("pred/judge-ft1.jsonl")
    held = {r["template"] for rs in recs.values() for r in rs.values()}
    by_fam: dict[str, list[bool]] = defaultdict(list)
    for i, r in pending.items():
        for f in set(r["families"]):
            by_fam[f].append(judged[i]["verified"])
    out["judge"] = {"pass": rate(j["verified"] for j in judged.values()),
                    "invalid_output": sum(j["split"] is None for j in judged.values()),
                    "pass_by_family": {f: rate(v) for f, v in sorted(by_fam.items())},
                    "gpu_hours": round(sum(j["latency_s"] for j in judged.values()) / 3600, 3)}
    out["ft2_pool"] = ft2_pool(pending, judged, read("pairs_train.jsonl"), held)
    out["provenance"] = provenance(cfg, cfg["seed"])
    return out


def extra_people(rec: dict) -> bool | None:
    """Seed s37 names the payer and three eaters; True when another clause adds more people."""
    if "s37" not in rec["seed_ids"]:
        return None
    m = re.search(r"(?:con|còn) (.+?) (?:deu|đều) (?:an|ăn)", rec["sentence"])
    return len(rec["truth"]["people"]) > len(m.group(1).split(",")) + 1


def error_summary(recs: dict[str, dict], ok: dict[str, bool]) -> dict:
    review = json.loads(REVIEW.read_text(encoding="utf-8"))["errors"]
    bad = {i for i, o in ok.items() if not o}
    if bad != set(review):
        raise SystemExit(f"the review does not cover the errors: {sorted(bad ^ set(review))}")
    amb = {i for i, r in recs.items() if extra_people(r)} | {i for i, v in review.items() if v["gold"] == "ambiguous"}
    wrong = {i for i, v in review.items() if v["gold"] == "wrong"}
    clear = [o for i, o in ok.items() if i not in amb | wrong]
    return {"n_errors": len(bad), "by_category": Counter(v["category"] for v in review.values()),
            "by_gold": Counter(v["gold"] for v in review.values()),
            "also_wrong_head_count": sum(bool(v.get("head_count_wrong")) for v in review.values()),
            "s37_with_extra_people": rate(ok[i] for i, r in recs.items() if extra_people(r)),
            "exact_without_ambiguous_or_wrong_gold": rate(clear)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsets", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.subsets:
        write_subsets()
    if args.out:
        args.out.write_text(json.dumps(report(), indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
