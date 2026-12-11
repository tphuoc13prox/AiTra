"""D2 audit (split-data-gen plan): Phuoc marks 50 random kept paraphrased training pairs right or wrong.

    PYTHONPATH=src python scripts/audit_split_pairs.py

It refuses to run until the Gate 3 test sentences are hashed (``results/test-set/manifest-S.json``,
batch S), so Phuoc never reads training sentences before the test sentences are frozen. It never
reads ``D:/AiTraData/real``.

Each pair is shown readably: the item lines (1-based, ``xN`` for quantities), the sentence, and
the stored answer in plain Vietnamese. Keys: ``d`` = đúng, ``s`` = sai (optional note), ``b`` =
bỏ qua for now, ``q`` = stop. Marks are appended to a JSONL file outside git, so stopping and
starting again resumes. When all 50 are marked, a summary with ids and marks only (no sentences,
no notes) goes to ``results/split-data-gen/d2-audit.json``. Pass rule (plan D2): >= 45/50 right.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from aitra.eval.manifest import load_manifest
from aitra.paths import RESULTS_DIR, SYNTHETIC_DIR
from aitra.schema import SplitInstruction

PAIRS = SYNTHETIC_DIR / "splits" / "v1" / "pairs_train.jsonl"
MARKS = SYNTHETIC_DIR / "splits" / "v1" / "audit-d2-marks.jsonl"
MANIFEST_S = RESULTS_DIR / "test-set" / "manifest-S.json"
SUMMARY = RESULTS_DIR / "split-data-gen" / "d2-audit.json"
N_AUDIT, PASS_MIN, SEED = 50, 45, 20261214


def require_manifest_s(path: Path) -> None:
    """Refuse unless the Gate 3 sentences are hashed (batch S with at least one row)."""
    if not Path(path).is_file():
        raise SystemExit(f"{path} does not exist yet: hash the Gate 3 test sentences (batch S) first, "
                         "then run the audit")
    try:
        m = load_manifest(path)
    except (ValueError, json.JSONDecodeError) as e:
        raise SystemExit(f"{path} is not a valid test-set manifest: {e}") from None
    if m.get("batch") != "S" or not m.get("counts", {}).get("sentence_rows"):
        raise SystemExit(f"{path} is not a batch-S manifest with sentence rows; refusing to show training pairs")


def load_pairs(path: Path, source: str | None) -> list[dict]:
    pairs = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if source is None or rec.get("source") == source:
                    pairs.append(rec)
    return sorted(pairs, key=lambda r: str(r["id"]))


def sample_pairs(pairs: Sequence[dict], n: int = N_AUDIT, seed: int = SEED) -> list[dict]:
    """Fixed-seed sample, independent of file order (pairs are sorted by id first)."""
    pairs = sorted(pairs, key=lambda r: str(r["id"]))
    return random.Random(seed).sample(pairs, min(n, len(pairs)))


def _names(names: Sequence[str]) -> str:
    return ", ".join(names)


def describe(rec: dict) -> list[str]:
    """The pair in readable Vietnamese: item lines, sentence, and who pays for what."""
    s = SplitInstruction.model_validate(rec["truth"])
    items = list(rec["items"])
    qty = list(rec.get("quantities") or [1.0] * len(items))
    default = list(s.default_people or s.people)
    by_item = {a.item: a for a in s.assignments}
    out = ["Món trên hóa đơn:"]
    out += [f"  {i + 1}. {name}" + (f" x{q:g}" if q != 1 else "") for i, (name, q) in enumerate(zip(items, qty))]
    out += ["", f"Câu: {rec['sentence']}", "", "Đáp án đã lưu:", f"  Người: {_names(s.people)}"]
    for i, name in enumerate(items):
        a, q = by_item.get(i), qty[i]
        if a is None:
            who = f"chia đều cho {_names(default)}" + ("" if s.default_people else " (cả bàn)")
        elif a.units is not None:
            own = ", ".join(f"{p} {u:g}" for p, u in zip(a.people, a.units))
            rest = q - sum(a.units)
            who = f"{own} (trên {q:g})" + (f"; còn {rest:g} chia đều cho {_names(default)}" if rest > 1e-9 else "")
        elif a.weights is not None and len(set(a.weights)) > 1:
            who = "theo tỉ lệ " + ", ".join(f"{p} {w:g} phần" for p, w in zip(a.people, a.weights))
        elif len(a.people) == 1:
            who = f"của {a.people[0]}"
        else:
            who = f"chia đều cho {_names(a.people)}"
        out.append(f"  Món {i + 1} ({name}): {who}")
    if s.default_people:
        out.append(f"  Món không nói tới: chia đều cho {_names(s.default_people)}")
    for t in s.treats:
        covers = "mọi người khác" if t.covers is None else _names(t.covers)
        which = "tất cả món" if t.items is None else "món " + ", ".join(str(i + 1) for i in t.items)
        out.append(f"  Bao: {t.payer} trả phần của {covers} ({which})")
    return out


def read_marks(path: Path) -> dict[str, dict]:
    marks: dict[str, dict] = {}
    if Path(path).is_file():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                marks[str(m["id"])] = m  # the last mark of an id wins
    return marks


def audit(sample: Sequence[dict], marks_path: Path, ask: Callable[[str], str] = input,
          show: Callable[[str], None] = print) -> dict[str, dict]:
    """Ask for every unmarked pair; append each answer to ``marks_path``. Returns all marks."""
    marks = read_marks(marks_path)
    Path(marks_path).parent.mkdir(parents=True, exist_ok=True)
    todo = [r for r in sample if str(r["id"]) not in marks]
    for k, rec in enumerate(todo, 1):
        show("\n" + "=" * 60 + f"\nCặp {len(marks) + 1}/{len(sample)}  (id {rec['id']})\n" + "=" * 60)
        for line in describe(rec):
            show(line)
        while True:
            key = ask("\nĐáp án đúng với câu không? [d] đúng / [s] sai / [b] bỏ qua / [q] dừng: ").strip().lower()
            if key in ("d", "s", "b", "q"):
                break
        if key == "q":
            break
        if key == "b":
            continue
        note = ask("Ghi chú (sai ở đâu; Enter để bỏ qua): ").strip() if key == "s" else ""
        mark = {"id": rec["id"], "ok": key == "d", "note": note}
        with Path(marks_path).open("a", encoding="utf-8") as f:
            f.write(json.dumps(mark, ensure_ascii=False) + "\n")
        marks[str(rec["id"])] = mark
    return marks


def summarize(sample: Sequence[dict], marks: dict[str, dict], pairs_path: Path, seed: int) -> dict:
    from aitra.eval.manifest import sha256_file
    from aitra.provenance import provenance

    ids = [str(r["id"]) for r in sample]
    done = [i for i in ids if i in marks]
    ok = sum(marks[i]["ok"] for i in done)
    config = {"pairs": str(pairs_path), "pairs_sha256": sha256_file(pairs_path), "n": len(ids), "seed": seed,
              "source": "paraphrase"}
    return {"audit": "D2", "n_sampled": len(ids), "n_marked": len(done), "right": ok, "wrong": len(done) - ok,
            "pass_rule": f">= {PASS_MIN}/{N_AUDIT} right", "passed": len(done) == len(ids) and ok >= PASS_MIN,
            "marks": {i: marks[i]["ok"] for i in done},  # ids and marks only: no sentences, no notes
            "provenance": provenance(config, seed)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=PAIRS)
    ap.add_argument("--marks", type=Path, default=MARKS)
    ap.add_argument("--manifest-s", type=Path, default=MANIFEST_S)
    ap.add_argument("--summary", type=Path, default=SUMMARY)
    ap.add_argument("--n", type=int, default=N_AUDIT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--source", default="paraphrase", help="pair source to sample ('any' = all)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    require_manifest_s(args.manifest_s)  # before the pairs file is even opened
    pairs = load_pairs(args.pairs, None if args.source == "any" else args.source)
    if not pairs:
        raise SystemExit(f"no '{args.source}' pairs in {args.pairs}")
    sample = sample_pairs(pairs, args.n, args.seed)
    if len(sample) < args.n:
        print(f"NOTE: only {len(sample)} '{args.source}' pairs available (< {args.n})")
    marks = audit(sample, args.marks)
    summary = summarize(sample, marks, args.pairs, args.seed)
    print(f"\nĐã chấm {summary['n_marked']}/{summary['n_sampled']}: đúng {summary['right']}, sai {summary['wrong']}")
    if summary["n_marked"] == summary["n_sampled"]:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"D2 {'ĐẠT' if summary['passed'] else 'KHÔNG ĐẠT'} (cần >= {PASS_MIN}/{N_AUDIT}). "
              f"Tóm tắt (chỉ id và dấu): {args.summary}")
    else:
        print("Chưa chấm xong; chạy lại lệnh này để tiếp tục.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
