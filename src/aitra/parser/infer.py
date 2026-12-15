"""Predictions of the split parsers in S5's runner format (parser-ft-plan.md).

    # keyword rules (CPU), frozen at s3-rules-v2
    PYTHONPATH=src python -m aitra.parser.infer --system rules --split dev --out <pred.jsonl>
    # rules-v3: the same plus multi-word names kept whole (--system rules-v3)
    # LLM: zero-shot (--adapter none) or fine-tuned (--adapter <checkpoint dir>)
    PYTHONPATH=src python -m aitra.parser.infer --system llm --adapter none --split dev --out <pred.jsonl>
    # bootstrap judge over the pending pool (plan step 6): fixed order, hard time budget
    PYTHONPATH=src python -m aitra.parser.infer --system llm --adapter <FT-1> --split pending --judge \
        --budget-hours 1.5 --out <judge.jsonl>
    # a committed id list instead of the whole split (ZS-512, Amendment 2026-12-13b)
    PYTHONPATH=src python -m aitra.parser.infer --system llm --adapter none --split dev \
        --ids-file results/parser-ft/zs512-ids.json --max-new-tokens 512 --out <pred.jsonl>
    # a sentences TSV instead of a synthetic split (Gate 3; reads only id, items and sentence)
    PYTHONPATH=src python -m aitra.parser.infer --system rules --tsv <sentences.tsv> --out <pred.jsonl>

One JSONL line per sentence: {"id", "split": <SplitInstruction dict> | null, "raw", "latency_s"};
judge lines add "verified" (the parse equals the stored truth under S5's canonical form).
An LLM run resumes: ids already in --out are skipped.

The app calls ``parse_split(sentence, items)`` (AITRA_PARSER=llm, docs/app-pipeline.md); ``load()`` and
``unload()`` are its optional model hooks. It loads the frozen FT-1 adapter; AITRA_PARSER_ADAPTER names
another adapter directory, or "none" for the zero-shot base.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from collections.abc import Sequence
from pathlib import Path

from aitra.parser.ft_data import Pair, load_pairs
from aitra.parser.prompt import parse_json_output
from aitra.parser.speaker import write_speaker
from aitra.paths import CHECKPOINTS_DIR
from aitra.provenance import provenance
from aitra.schema import LineItem, SplitInstruction


def rules_parse(sentence: str, items: Sequence[LineItem], system: str = "rules") -> SplitInstruction | None:
    from aitra.parser import rules, rules_v3

    module = {"rules": rules, "rules-v3": rules_v3}[system]
    try:
        return module.parse_split(sentence, list(items))
    except ValueError:  # ParseError included
        return None


def verified(pred: SplitInstruction | None, truth: SplitInstruction, quantities: Sequence[float]) -> bool:
    from aitra.eval.metrics import score_split

    return bool(score_split(pred, truth, quantities)["exact"])


def judge_order(pairs: list[Pair], seed: int) -> list[Pair]:
    """The pending pool in the pre-registered order: Random(seed) shuffle of the sorted ids."""
    ps = sorted(pairs, key=lambda p: p.id)
    random.Random(seed).shuffle(ps)
    return ps


def load_tsv_inputs(path: Path) -> list[Pair]:
    """The sentences of a Gate 3 TSV as parser inputs: id, items (``xN`` = quantity) and sentence. The label
    column is never read here; S5's runner reads it. Errors name the line only, never its text."""
    from aitra.data.splits.labeled_tsv import _rows, parse_item

    out: list[Pair] = []
    for lineno, row in _rows(path):
        try:
            rid, cells, sentence = (c.strip() for c in row[:3])
            items = [LineItem(name=n, quantity=q, amount=0) for n, q in map(parse_item, filter(str.strip, cells.split("|")))]
            ok = bool(rid and items and sentence)
        except ValueError:
            ok = False
        if not ok:
            raise SystemExit(f"{path.name} line {lineno}: no usable id, items and sentence")
        out.append(Pair(rid, items, sentence, truth=None))
    if len({p.id for p in out}) != len(out):
        raise SystemExit(f"{path.name}: duplicate ids")
    return out


def pick_ids(pairs: list[Pair], ids_file: Path, split: str) -> list[Pair]:
    """Only the pairs listed under ``split`` in a committed id list, in the split's own order."""
    ids = json.loads(ids_file.read_text(encoding="utf-8"))[split]["ids"]
    want = set(ids)
    picked = [p for p in pairs if p.id in want]
    if len(want) != len(ids) or len(picked) != len(ids):
        raise SystemExit(f"{ids_file} [{split}]: {len(ids)} ids, {len(want)} distinct, {len(picked)} found")
    return picked


def _line(pair: Pair, pred: SplitInstruction | None, raw: str | None, latency: float, judge: bool) -> dict:
    rec = {"id": pair.id, "split": json.loads(pred.model_dump_json()) if pred else None, "raw": raw,
           "latency_s": round(latency, 4)}
    if judge:
        rec["verified"] = verified(pred, pair.truth, pair.quantities)
    return rec


def decode_output(raw: str, n_items: int) -> SplitInstruction | None:
    """Model text to instruction: the first valid JSON object, then the speaker written ``Tôi``."""
    instr = parse_json_output(raw, n_items)
    return None if instr is None else write_speaker(instr)


class LLMParser:
    """Base model in NF4 (+ optional LoRA adapter), greedy, the fixed prompt, batched left-padded."""

    def __init__(self, cfg: dict, adapter: Path | None, batch_size: int, cpu_smoke: bool = False):
        from aitra.parser.llm_prompt import load_instruction
        from aitra.parser.model import load_base, load_tokenizer

        self.instruction = load_instruction()
        self.tok = load_tokenizer(cfg)
        self.tok.padding_side = "left"
        model = load_base(cfg, cpu_smoke)
        if adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter))
        self.model = model.eval()
        self.max_new = cfg["decode"]["max_new_tokens"]
        self.batch_size = batch_size

    def parse_batch(self, pairs: list[Pair]) -> list[tuple[SplitInstruction | None, str, float]]:
        import torch

        from aitra.parser.llm_prompt import prompt_text

        texts = [prompt_text(self.tok, self.instruction, p.sentence, p.items) for p in pairs]
        from aitra.parser.model import device

        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device())
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        per = (time.perf_counter() - t0) / len(pairs)
        outs = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [(decode_output(o, len(p.items)), o, per) for p, o in zip(pairs, outs)]


# --------------------------------------------------------------------------------------------
# App entry point (aitra.app, AITRA_PARSER=llm). The app's ModelManager serialises the calls.
# --------------------------------------------------------------------------------------------

FINAL_ADAPTER = CHECKPOINTS_DIR / "parser" / "ft2" / "step-00740"  # chosen 2026-12-14 (parser-ft-plan.md, 14i)
ADAPTER_ENV = "AITRA_PARSER_ADAPTER"  # adapter directory for parse_split; "none" = zero-shot base
_PARSER: LLMParser | None = None


def app_adapter() -> Path | None:
    """Adapter directory for parse_split: AITRA_PARSER_ADAPTER, or the frozen checkpoint if unset or empty.
    None (zero-shot base) only for an explicit "none". A missing adapter raises: the app must never
    answer with the base model while it claims to run the fine-tuned parser."""
    value = os.environ.get(ADAPTER_ENV, "").strip()
    if value.lower() == "none":
        return None
    path = Path(value) if value else FINAL_ADAPTER
    missing = [n for n in ("adapter_config.json", "adapter_model.safetensors") if not (path / n).is_file()]
    if missing:
        raise FileNotFoundError(f"parser adapter not found: {path} has no {' or '.join(missing)}. Set {ADAPTER_ENV} "
                                f"to the adapter folder, or to \"none\" for the zero-shot base model.")
    return path


def load() -> None:
    """Load base + adapter once, under the same GPU guard and memory cap as the CLI."""
    global _PARSER
    if _PARSER is not None:
        return
    from aitra.parser.model import gpu_guard, load_config

    adapter = app_adapter()  # a wrong path fails before any weight is loaded
    cfg = load_config()
    try:
        gpu_guard(cfg["memory_cap_gib"])
    except SystemExit as e:  # a busy GPU must trigger the app's fallback, not stop the server
        raise RuntimeError(str(e)) from e
    _PARSER = LLMParser(cfg, adapter, batch_size=1)


def unload() -> None:
    """Drop the model and give its GPU memory back; the next call loads it again."""
    global _PARSER
    if _PARSER is None:
        return
    _PARSER = None
    gc.collect()
    import torch

    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def parse_split(sentence: str, items: list[LineItem]) -> SplitInstruction:
    """One sentence with the LLM parser. Raises ``aitra.parser.ParseError`` when the output is not a
    valid SplitInstruction for these items, so the app falls back to the rules."""
    from aitra.parser.rules import ParseError

    if not sentence.strip() or not items:
        raise ParseError("empty sentence or no items")
    load()
    pair = Pair("app", list(items), sentence, truth=None)  # parse_batch reads only sentence and items
    instr, raw, _ = _PARSER.parse_batch([pair])[0]
    if instr is None:
        raise ParseError(f"invalid LLM output: {raw[:200]!r}")
    return instr


def _drop_cut_line(out: Path) -> None:
    """A run killed while writing can leave a half line at the end; the resumed run predicts it again."""
    if not out.exists():
        return
    data = out.read_bytes()
    if data and not data.endswith(b"\n"):
        with out.open("r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)


def _done_ids(out: Path) -> set[str]:
    if not out.exists():
        return set()
    with out.open(encoding="utf-8") as f:
        return {json.loads(ln)["id"] for ln in f if ln.strip()}


def _parse_chunk(parser: LLMParser, chunk: list[Pair]) -> tuple[list, bool]:
    """One batch; after a CUDA OOM the same batch in halves (Amendment 2026-12-11b). The retry runs after
    the except block: inside it, the live traceback would keep the failed batch's tensors on the card."""
    import torch

    try:
        return parser.parse_batch(chunk), False
    except torch.OutOfMemoryError:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    h = max(1, len(chunk) // 2)
    return [r for j in range(0, len(chunk), h) for r in parser.parse_batch(chunk[j:j + h])], True


def budget_stop(out: Path, hours: float, now: float) -> float:
    """Wall-clock stop for a GPU time budget. A resumed run gets what is left: the batch times already in
    ``out`` (each line carries its share of its batch) count as used, the time between runs does not."""
    used = 0.0
    if out.exists():
        with out.open(encoding="utf-8") as f:
            used = sum(json.loads(ln)["latency_s"] for ln in f if ln.strip())
    return now + hours * 3600 - used


def _parse_stop(s: str | None) -> float | None:
    return None if s is None else time.mktime(time.strptime(s, "%Y-%m-%d %H:%M"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=["rules", "rules-v3", "llm"], required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--split", choices=["dev", "dev_unseen", "pending", "speaker", "shared"])
    src.add_argument("--tsv", type=Path, help="sentences TSV (id, items, sentence, label); the label is not read")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter", help="'none' for zero-shot, or a checkpoint directory")
    ap.add_argument("--batch-size", type=int, help="default: ft_config decode.batch_size (set by the fit check)")
    ap.add_argument("--judge", action="store_true", help="pending pool: fixed order, adds 'verified'")
    ap.add_argument("--stop-at", help="'YYYY-MM-DD HH:MM': no new batch after this time (judge budget)")
    ap.add_argument("--stop-file", type=Path, help="when this file appears: finish the batch, write no meta, exit 7")
    ap.add_argument("--budget-hours", type=float, help="no new batch after this much GPU time, resumes included (judge budget)")
    ap.add_argument("--ids-file", type=Path, help="JSON {split: {'ids': [...]}}: only these ids of --split")
    ap.add_argument("--cpu-smoke", action="store_true", help="code-path test (model.CPU_SMOKE): float32 on the CPU, 2 threads, no cap")
    ap.add_argument("--limit", type=int, help="only the first N sentences (smoke tests)")
    ap.add_argument("--max-new-tokens", type=int, help="override decode.max_new_tokens (ZS-512, smoke tests)")
    args = ap.parse_args(argv)
    started = time.time()

    from aitra.parser.model import load_config

    if args.tsv and (args.judge or args.ids_file):
        raise SystemExit("--judge and --ids-file need --split")
    cfg = load_config()
    pairs = load_tsv_inputs(args.tsv) if args.tsv else load_pairs(args.split)
    if args.judge:
        pairs = judge_order(pairs, cfg["judge"]["order_seed"])
    if args.ids_file:
        pairs = pick_ids(pairs, args.ids_file, args.split)
    if args.limit:
        pairs = pairs[:args.limit]
    if args.max_new_tokens:
        cfg["decode"]["max_new_tokens"] = args.max_new_tokens
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.system != "llm":
        with args.out.open("w", encoding="utf-8") as f:
            for p in pairs:
                t0 = time.perf_counter()
                pred = rules_parse(p.sentence, p.items, args.system)
                f.write(json.dumps(_line(p, pred, None, time.perf_counter() - t0, args.judge), ensure_ascii=False) + "\n")
        print(f"{args.system}: {len(pairs)} predictions -> {args.out}")
        return

    if args.adapter is None:
        raise SystemExit("--adapter is required for --system llm ('none' for zero-shot)")
    from aitra.parser.model import gpu_guard

    if args.cpu_smoke:
        import torch as _t

        from aitra.parser.model import CPU_SMOKE

        _t.set_num_threads(CPU_SMOKE["threads"])
        guard = {"cpu_smoke": True}
    else:
        guard = gpu_guard(cfg["memory_cap_gib"])
    bs = args.batch_size or cfg["decode"]["batch_size"]
    if bs is None:
        raise SystemExit("no batch size: pass --batch-size or set decode.batch_size after the fit check")
    parser = LLMParser(cfg, None if args.adapter == "none" else Path(args.adapter), bs, args.cpu_smoke)
    _drop_cut_line(args.out)
    done = _done_ids(args.out)
    todo = [p for p in pairs if p.id not in done]
    stop = _parse_stop(args.stop_at)
    if args.budget_hours is not None:
        left = budget_stop(args.out, args.budget_hours, started)
        stop = left if stop is None else min(stop, left)
    stopped = False
    oom_retries = 0
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with args.out.open("a", encoding="utf-8") as f:
        for k in range(0, len(todo), bs):
            if stop is not None and time.time() >= stop:
                stopped = True
                break
            if args.stop_file is not None and args.stop_file.exists():
                print(f"stopped on request, {len(_done_ids(args.out))} of {len(pairs)} done", flush=True)
                raise SystemExit(7)  # train.STOPPED
            chunk = todo[k:k + bs]
            results, retried = _parse_chunk(parser, chunk)
            oom_retries += retried
            for p, (pred, raw, lat) in zip(chunk, results):
                f.write(json.dumps(_line(p, pred, raw, lat, args.judge), ensure_ascii=False) + "\n")
            f.flush()
    meta = {"system": "llm", "adapter": args.adapter, "split": args.split, "tsv": str(args.tsv) if args.tsv else None, "n": len(pairs),
            "done": len(_done_ids(args.out)), "stopped_early_by_time": stopped, "guard": guard, "batch_size": bs, "oom_retries": oom_retries,
            "max_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3 if torch.cuda.is_available() else None,
            "cpu_smoke": args.cpu_smoke, "limit": args.limit, "max_new_tokens": cfg["decode"]["max_new_tokens"],
            "ids_file": str(args.ids_file) if args.ids_file else None, "budget_hours": args.budget_hours,
            "provenance": provenance(cfg, cfg["seed"])}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
