"""Stage 2: templates → paraphrases (Qwen3-4B) → verify → round-trip → dedupe → train/dev/dev_unseen.

Amendment 2026-12-10 (correct labels before variety): every template fill is kept (label correct by
construction); a paraphrase is kept only if it passes the invariants and the frozen rules or the
strict Qwen round-trip give exactly the truth; in train, paraphrases are at most 50% of each family
(the template's family set). Only the first ``n_para`` templates are paraphrased.

docs/experiments/split-data-gen-plan.md, *Pipeline* steps 1–6 and *Frozen settings*. Every model
output is cached (``paraphrases.jsonl``, ``roundtrip.jsonl``) so the run resumes after a stop.

    PYTHONPATH=src python -m aitra.data.splits.stage2 --seeds D:/AiTraData/synthetic/splits/seeds \
        --receipts D:/AiTraData/synthetic/receipts/v1 --n 6000 --out D:/AiTraData/synthetic/splits/v1 \
        --summary results/split-data-gen/summary.json

Style examples shown to the paraphraser are other filled templates from training patterns only,
never from the ``dev_unseen`` patterns, so their wording cannot leak into training sentences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from aitra.data.splits.items import load_receipt_item_lists
from aitra.data.splits.paraphrase import PARAPHRASE_INSTRUCTION, paraphrase_messages
from aitra.data.splits.sample import DrinkReceiptError, Example, SampleError, drink_safe, sample_example
from aitra.data.splits.seedgen import roundtrip_messages, roundtrip_ok
from aitra.data.splits.seeds import load_names, load_seeds
from aitra.data.splits.surface import RATES as SURFACE_RATES
from aitra.data.splits.surface import transform as surface_transform
from aitra.data.splits.verify import check_invariants, rules_agree
from aitra.parser.prompt import ZERO_SHOT_INSTRUCTION
from aitra.parser.text import fold
from aitra.schema import SplitInstruction

SEED = 1209
N_PARAPHRASES = 2
PARA_MAX_NEW_TOKENS = 96
RT_MAX_NEW_TOKENS = 320
N_STYLE_EXAMPLES = 3
CAP_PER_TEMPLATE = 3
DEV_SIZE = 500
PARA_SHARE_MAX = 0.5  # per family in train (Amendment 2026-12-10)
RT_BATCH_SIZE = 6  # D5: <= 4.5 GiB reserved


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_many(path: Path, recs: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def example_from_json(d: dict) -> Example:
    return Example(items=d["items"], quantities=d["quantities"], sentence=d["sentence"],
                   truth=SplitInstruction.model_validate(d["truth"]), seed_ids=d["seed_ids"], families=d["families"],
                   mentions={int(k): v for k, v in d["mentions"].items()}, numbers=d["numbers"])


def sample_templates(n: int, patterns, joiners, names, receipts, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    safe = [r for r in receipts if drink_safe([x for x, _ in r])]
    out: list[dict] = []
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > n * 50:
            raise SystemExit(f"could only sample {len(out)} templates")
        r = rng.choice(receipts)
        try:
            try:
                ex = sample_example(rng, patterns, joiners, names, [x for x, _ in r], [q for _, q in r])
            except DrinkReceiptError as e:  # keep the drawn patterns, use a receipt bao_nuoc can be filled on
                r = rng.choice(safe)
                ex = sample_example(rng, patterns, joiners, names, [x for x, _ in r], [q for _, q in r], chosen=e.chosen)
        except SampleError:
            continue
        out.append({"id": f"t{len(out):05d}", **ex.to_json(), "numbers": ex.numbers})
    return out


def clean_paraphrase(text: str) -> str:
    for line in text.splitlines():
        line = line.strip().strip("\"'`“”").strip()
        if line:
            return line
    return ""


def assign_split(templates: list[dict], dev_unseen_ids: set[str]) -> None:
    for t in templates:
        t["split"] = "dev_unseen" if set(t["seed_ids"]) & dev_unseen_ids else "trainable"


def run(seeds_dir: Path, receipts: list[list[tuple[str, float]]], out: Path, n: int,
        model_factory: Callable[[], object], dev_unseen_ids: list[str], summary_path: Path | None = None,
        batch_size: int = 16, receipts_desc: str = "", n_para: int | None = None, rt_batch_size: int = RT_BATCH_SIZE,
        rt_scope: str = "unverified", dev_size: int = DEV_SIZE, stop_at: float | None = None,
        gpu_free_flag: Path | None = None,
        surface: bool = False) -> dict:
    if rt_scope not in ("unverified", "all", "none"):
        raise ValueError(rt_scope)
    n_para = n if n_para is None else min(n_para, n)
    out.mkdir(parents=True, exist_ok=True)
    patterns, joiners = load_seeds(seeds_dir / "seed_patterns.tsv")
    names = load_names(seeds_dir / "names.txt")
    unseen = set(dev_unseen_ids)
    if not unseen <= {p.id for p in patterns}:
        raise SystemExit(f"dev_unseen ids {sorted(unseen)} not in the seed file")

    tpl_path = out / "templates.jsonl"
    templates = _load_jsonl(tpl_path)
    if len(templates) != n:
        templates = sample_templates(n, patterns, joiners, names, receipts)
        tpl_path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in templates), encoding="utf-8")
    assign_split(templates, unseen)
    examples = {t["id"]: example_from_json(t) for t in templates}

    model = None

    def get_model(bs: int):
        nonlocal model
        if model is None:
            model = model_factory()
        if hasattr(model, "batch_size"):
            model.batch_size = bs
        return model

    # Paraphrase: N_PARAPHRASES samples per template; batches seeded by batch index.
    para_path = out / "paraphrases.jsonl"
    para = {}
    for r in _load_jsonl(para_path):
        para[(r["template"], r["j"])] = r
    cached_para_at_start = len(para)
    style_pool = [t["sentence"] for t in templates if t["split"] != "dev_unseen"]
    style_rng = random.Random(f"{SEED}-style")
    style = {t["id"]: style_rng.sample(style_pool, N_STYLE_EXAMPLES) for t in templates}
    para_ids = {t["id"] for t in templates[:n_para]}
    jobs = [(t, j) for t in templates[:n_para] for j in range(N_PARAPHRASES)]
    per_batch = batch_size
    stopped_early = False
    for b in range(0, len(jobs), per_batch):
        chunk = jobs[b:b + per_batch]
        if all((t["id"], j) in para for t, j in chunk):
            continue
        if stop_at is not None and time.time() >= stop_at:
            stopped_early = True  # GPU budget: the rest of the templates stay unparaphrased (resumable)
            break
        convs = [paraphrase_messages(t["sentence"], [s for s in style[t["id"]] if s != t["sentence"]]) for t, _ in chunk]
        outs = get_model(batch_size).chat(convs, max_new_tokens=PARA_MAX_NEW_TOKENS, sample=True, seed=SEED + b // per_batch)
        recs = [{"template": t["id"], "j": j, "raw": o, "sentence": clean_paraphrase(o)} for (t, j), o in zip(chunk, outs)]
        _append_many(para_path, recs)
        for r in recs:
            para[(r["template"], r["j"])] = r

    if rt_scope == "none":  # no more GPU work: free it before the CPU verify and split
        if model is not None and hasattr(model, "release"):
            model.release()
        if gpu_free_flag is not None:
            gpu_free_flag.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + " S3 stage 2 released the GPU\n",
                                     encoding="utf-8")

    # Verify: invariants, then rules; the rest waits for the model round-trip.
    cands = []
    for t in templates:
        ex = examples[t["id"]]
        cands.append({"id": f"{t['id']}-t", "template": t["id"], "source": "template", "sentence": t["sentence"]})
        if t["id"] not in para_ids or not all((t["id"], j) in para for j in range(N_PARAPHRASES)):
            continue
        for j in range(N_PARAPHRASES):
            cands.append({"id": f"{t['id']}-p{j}", "template": t["id"], "source": "paraphrase",
                          "sentence": para[(t["id"], j)]["sentence"]})
    for c in cands:
        ex = examples[c["template"]]
        if not c["sentence"]:
            c["invariant_failures"], c["rules_agree"], c["verified_by"] = ["empty"], False, "reject"
            continue
        inv = check_invariants(c["sentence"], ex)
        c["invariant_failures"] = inv.reasons
        c["rules_agree"] = rules_agree(c["sentence"], ex)
        if c["source"] == "template":
            c["verified_by"] = "template"  # wording from the seed, answer by code
        elif not inv.ok:
            c["verified_by"], c["reject_reason"] = "reject", "invariants"
        elif c["rules_agree"]:
            c["verified_by"] = "rules"
        else:
            c["verified_by"] = "pending_roundtrip"
    need_rt = [] if rt_scope == "none" else [c for c in cands if c["verified_by"] == "pending_roundtrip"
                                            or (rt_scope == "all" and c["verified_by"] == "rules")]
    pending = []
    if rt_scope == "none":  # Amendment 2026-12-10: unverified paraphrases go to a pending pool, never to train
        for c in cands:
            if c["verified_by"] == "pending_roundtrip":
                c["verified_by"] = "pending"
                pending.append(c)

    # Surface transforms of template fills (labels re-spelled with the sentence, never changed)
    surface_counts: Counter[str] = Counter()
    if surface:
        srng = random.Random(f"{SEED}-surface")
        for c in cands:
            if c["source"] != "template":
                continue
            sent, truth, applied = surface_transform(srng, examples[c["template"]])
            surface_counts.update(applied or ["none"])
            if applied and not applied[0].startswith("rejected"):
                c["sentence"], c["truth_override"], c["surface"] = sent, truth, applied

    rt_path = out / "roundtrip.jsonl"
    rt = {r["id"]: r for r in _load_jsonl(rt_path)}
    todo = [c for c in need_rt if rt.get(c["id"], {}).get("sentence") != c["sentence"]]
    for b in range(0, len(todo), rt_batch_size):
        chunk = todo[b:b + rt_batch_size]
        exs = [examples[c["template"]] for c in chunk]
        convs = [roundtrip_messages(_with_sentence(ex, c["sentence"])) for ex, c in zip(exs, chunk)]
        outs = get_model(rt_batch_size).chat(convs, max_new_tokens=RT_MAX_NEW_TOKENS, sample=False)
        recs = [{"id": c["id"], "sentence": c["sentence"], "output": o,
                 "ok": roundtrip_ok(o, _with_sentence(ex, c["sentence"]))} for c, ex, o in zip(chunk, exs, outs)]
        _append_many(rt_path, recs)
        rt.update({r["id"]: r for r in recs})
    for c in need_rt:
        c["roundtrip_ok"] = rt[c["id"]]["ok"]
        if c["verified_by"] == "pending_roundtrip":
            c["verified_by"] = "roundtrip" if c["roundtrip_ok"] else "reject"
            if not c["roundtrip_ok"]:
                c["reject_reason"] = "unverified"

    # Dedupe (folded sentence + item list), cap paraphrases per template, split.
    seen: set = set()
    kept, rejected = [], []
    per_template: Counter[str] = Counter()
    for c in cands:
        ex = examples[c["template"]]
        if c["verified_by"] == "reject":
            rejected.append(c)
            continue
        if c["verified_by"] == "pending":
            continue
        key = (" ".join(fold(c["sentence"]).split()), tuple(ex.items))
        if key in seen:
            c["drop"] = "duplicate"
            continue
        if c["source"] == "paraphrase":
            if per_template[c["template"]] >= CAP_PER_TEMPLATE:
                c["drop"] = "cap"
                continue
            per_template[c["template"]] += 1
        seen.add(key)
        kept.append(c)

    tsplit = {t["id"]: t["split"] for t in templates}
    unseen_pairs = [c for c in kept if tsplit[c["template"]] == "dev_unseen"]
    rest = [c for c in kept if tsplit[c["template"]] != "dev_unseen"]
    rng = random.Random(SEED)
    # dev: whole templates, so a template's paraphrases never sit in both train and dev
    rest_templates = sorted({c["template"] for c in rest})
    rng.shuffle(rest_templates)
    per_tid = Counter(c["template"] for c in rest)
    dev_t: set[str] = set()
    n_dev = 0
    for tid in rest_templates:
        if n_dev >= dev_size:
            break
        dev_t.add(tid)
        n_dev += per_tid[tid]
    dev = [c for c in rest if c["template"] in dev_t]
    train_all = [c for c in rest if c["template"] not in dev_t]
    # Per family (the template's family set), paraphrases <= PARA_SHARE_MAX of the family's train pairs.
    fam_key = {t["id"]: "+".join(sorted(set(t["families"]))) for t in templates}
    by_fam: dict[str, dict[str, list]] = {}
    for c in train_all:
        by_fam.setdefault(fam_key[c["template"]], {"template": [], "paraphrase": []})[c["source"]].append(c)
    train = []
    for key in sorted(by_fam):
        tpl, par = by_fam[key]["template"], by_fam[key]["paraphrase"]
        limit = int(len(tpl) * PARA_SHARE_MAX / (1 - PARA_SHARE_MAX))
        if len(par) > limit:
            par = sorted(par, key=lambda c: c["id"])
            rng.shuffle(par)
            for c in par[limit:]:
                c["drop"] = "cap_family"
            par = par[:limit]
        train += tpl + par
    train.sort(key=lambda c: c["id"])

    def record(c: dict, split: str) -> dict:
        ex = examples[c["template"]]
        return {"id": c["id"], "split": split, "source": c["source"], "template": c["template"], "seed_ids": ex.seed_ids,
                "families": ex.families, "items": ex.items, "quantities": ex.quantities, "sentence": c["sentence"],
                "truth": c.get("truth_override", ex.truth).model_dump(exclude={"schema_version"}),
                "verified_by": c["verified_by"], "surface": c.get("surface", []),
                "rules_agree": c["rules_agree"], "roundtrip_ok": c.get("roundtrip_ok"),
                "invariant_failures": c["invariant_failures"]}

    files = {"pairs_train.jsonl": [record(c, "train") for c in train],
             "pairs_dev.jsonl": [record(c, "dev") for c in dev],
             "pairs_dev_unseen.jsonl": [record(c, "dev_unseen") for c in unseen_pairs],
             "rejected.jsonl": [record(c, "rejected") for c in rejected],
             "pending.jsonl": [record(c, "pending") for c in pending]}
    for name, recs in files.items():
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")

    summary = _summary(cands, kept, files, templates, model)
    summary["paraphrased_templates"] = len({c["template"] for c in cands if c["source"] == "paraphrase"})
    summary["stopped_early_by_time"] = stopped_early
    summary["resume"] = {"cached_paraphrases_at_start": cached_para_at_start,
                         "note": "a resumed run reuses cached paraphrases (batch seeds = 1209 + batch index, "
                                 "so the rest is generated as in an uninterrupted run); not an amendment"}
    summary["pending_pool"] = len(pending)
    by_fam: dict[str, Counter] = {}
    for c in cands:
        if c["source"] == "paraphrase":
            key = "+".join(sorted(set(examples[c["template"]].families)))
            by_fam.setdefault(key, Counter())[c["verified_by"]] += 1
    summary["paraphrase_verdicts_by_family"] = {k: dict(v) for k, v in sorted(by_fam.items())}
    summary["surface"] = {"rates": SURFACE_RATES, "counts": dict(surface_counts)} if surface else None
    from aitra.provenance import provenance

    config = {"stage": "paraphrase", "n_templates": n, "n_paraphrases": N_PARAPHRASES,
              "para_max_new_tokens": PARA_MAX_NEW_TOKENS, "rt_max_new_tokens": RT_MAX_NEW_TOKENS,
              "style_examples": N_STYLE_EXAMPLES, "cap_per_template": CAP_PER_TEMPLATE, "dev_size": dev_size,
              "amendment": "2026-12-10", "n_para": n_para, "para_share_max_per_family": PARA_SHARE_MAX,
              "batch_size": batch_size, "rt_batch_size": rt_batch_size, "rt_scope": rt_scope,
              "stop_at": stop_at, "surface": surface, "dev_unseen_ids": sorted(unseen),
              "seeds_sha256": _sha256(seeds_dir / "seed_patterns.tsv"), "names_sha256": _sha256(seeds_dir / "names.txt"),
              "receipts": receipts_desc,
              "prompt_sha256": {"paraphrase": hashlib.sha256(PARAPHRASE_INSTRUCTION.encode()).hexdigest(),
                                "zero_shot": hashlib.sha256(ZERO_SHOT_INSTRUCTION.encode()).hexdigest()}}
    summary["provenance"] = provenance(config, SEED)
    (out / "manifest.json").write_text(json.dumps({**summary, "files": list(files)}, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    if summary_path:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _with_sentence(ex: Example, sentence: str) -> Example:
    return Example(items=ex.items, quantities=ex.quantities, sentence=sentence, truth=ex.truth, seed_ids=ex.seed_ids,
                   families=ex.families, mentions=ex.mentions, numbers=ex.numbers)


def _summary(cands, kept, files, templates, model) -> dict:
    """Counts only (no sentences): goes to git."""
    para = [c for c in cands if c["source"] == "paraphrase"]
    kept_para = [c for c in kept if c["source"] == "paraphrase"]
    train = files["pairs_train.jsonl"]
    fam_counts: Counter[str] = Counter(f for r in train for f in set(r["families"]))
    treat = {"bao", "bao_mon", "bao_nuoc", "tra_phan", "tru"}
    by_v = Counter(c["verified_by"] for c in para)
    inv_fail = Counter("lost_marker" if "lost marker" in reason else reason.split(" ")[0]
                       for c in para for reason in c["invariant_failures"])
    n_train = len(train)
    return {
        "templates": len(templates),
        "paraphrase_candidates": len(para),
        "paraphrase_verdicts": dict(by_v),
        "paraphrase_yield": round((by_v["rules"] + by_v["roundtrip"]) / len(para), 4) if para else None,
        "invariant_failure_kinds": dict(inv_fail),
        "kept_after_dedupe": {"paraphrase": len(kept_para), "template": len(kept) - len(kept_para)},
        "splits": {k.replace("pairs_", "").replace(".jsonl", ""): len(v) for k, v in files.items()},
        "train_by_source": dict(Counter(r["source"] for r in train)),
        "train_by_verified": dict(Counter(r["verified_by"] for r in train)),
        "train_share_by_verified": {k: round(v / n_train, 4) for k, v in Counter(r["verified_by"] for r in train).items()} if n_train else {},
        "paraphrase_reject_reasons": dict(Counter(c.get("reject_reason") for c in para if c["verified_by"] == "reject")),
        "paraphrase_drops": dict(Counter(c["drop"] for c in para if c.get("drop"))),
        "roundtrip_logged": {"n": sum("roundtrip_ok" in c for c in para), "ok": sum(bool(c.get("roundtrip_ok")) for c in para),
                             "ok_among_rules_verified": sum(bool(c.get("roundtrip_ok")) for c in para if c["verified_by"] == "rules"),
                             "n_rules_verified_checked": sum("roundtrip_ok" in c and c["verified_by"] == "rules" for c in para)},
        "sl_unequal_share": (lambda sl: round(sum(any(a.get("weights") or a.get("units") for a in r["truth"]["assignments"])
                                                  for r in sl) / len(sl), 4) if sl else None)(
            [r for r in train if "sl" in r["families"]]),
        "train_family_share": {f: round(k / n_train, 4) for f, k in sorted(fam_counts.items())} if n_train else {},
        "criteria": {
            "D1_kept_train_dev": n_train + len(files["pairs_dev.jsonl"]),
            "D3_treat_or_exclusion_share": round(sum(1 for r in train if set(r["families"]) & treat) / n_train, 4) if n_train else None,
            "D4_roundtrip_share_of_kept_paraphrases": round(sum(c["verified_by"] == "roundtrip" for c in kept_para) / len(kept_para), 4) if kept_para else None,
            "D5_peak_reserved_gib": model.stats()["peak_reserved_gib"] if model is not None and hasattr(model, "stats") else None,
        },
        "gpu": model.stats() if model is not None and hasattr(model, "stats") else None,
    }


def _parse_stop(hhmm: str | None) -> float | None:
    if not hhmm:
        return None
    if " " in hhmm.strip():  # "YYYY-MM-DD HH:MM"
        return time.mktime(time.strptime(hhmm.strip(), "%Y-%m-%d %H:%M"))
    h, m = (int(x) for x in hhmm.split(":"))
    now = time.localtime()
    return time.mktime((now.tm_year, now.tm_mon, now.tm_mday, h, m, 0, 0, 0, -1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=Path, required=True)
    ap.add_argument("--receipts", type=Path, required=True, help="S2 v1 folder (labels/ + splits/train.txt)")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--batch-size", type=int, default=16, help="paraphrase batch")
    ap.add_argument("--rt-batch-size", type=int, default=RT_BATCH_SIZE)
    ap.add_argument("--n-para", type=int, help="paraphrase only the first N templates (default: all)")
    ap.add_argument("--rt-scope", choices=("unverified", "all", "none"), default="unverified")
    ap.add_argument("--dev-size", type=int, default=DEV_SIZE, help="about this many dev pairs (the pilot uses fewer)")
    ap.add_argument("--stop-at", help="local time 'HH:MM' (today) or 'YYYY-MM-DD HH:MM' after which no new "
                    "paraphrase batch starts")
    ap.add_argument("--gpu-free-flag", type=Path, help="file written once the model is unloaded (rt-scope none)")
    ap.add_argument("--surface", action="store_true", help="surface transforms of template fills (no model)")
    args = ap.parse_args(argv)
    if args.gpu_free_flag is not None:  # the flag is written even if the run fails after loading the model
        import atexit

        def _flag_on_exit(flag=args.gpu_free_flag):
            if not flag.exists():
                flag.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + " S3 stage 2 exited; GPU free\n", encoding="utf-8")
        atexit.register(_flag_on_exit)

    seeds_manifest = json.loads((args.seeds / "manifest.json").read_text(encoding="utf-8"))
    train_ids = set((args.receipts / "splits" / "train.txt").read_text(encoding="utf-8").split())
    receipts = [r for r in load_receipt_item_lists(args.receipts / "labels", ids=train_ids) if len(r) >= 2]

    def factory():
        import torch

        from aitra.data.splits.qwen import QwenChat

        free, _ = torch.cuda.mem_get_info()
        if free < 4.6 * 2**30:
            raise SystemExit(f"only {free / 2**30:.2f} GiB free on the GPU: another job is running")
        return QwenChat(batch_size=args.batch_size)

    s = run(args.seeds, receipts, args.out, args.n, factory, seeds_manifest["dev_unseen_ids"], args.summary,
            args.batch_size, receipts_desc=f"{args.receipts} train ({len(receipts)})", n_para=args.n_para,
            rt_batch_size=args.rt_batch_size, rt_scope=args.rt_scope, dev_size=args.dev_size,
            stop_at=_parse_stop(args.stop_at), surface=args.surface, gpu_free_flag=args.gpu_free_flag)
    print(json.dumps({k: s[k] for k in ("paraphrase_verdicts", "paraphrase_yield", "paraphrase_reject_reasons", "splits",
                                        "train_share_by_verified", "roundtrip_logged", "criteria", "gpu")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
