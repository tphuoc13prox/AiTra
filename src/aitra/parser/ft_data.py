"""Training and eval data of the LLM split parser (parser-ft-plan.md).

Pairs come from split-data-gen v1 (``pairs_train/dev/dev_unseen.jsonl``, ``pending.jsonl``).
Input ids = chat prompt, labels = -100 there; the target is the JSON plus ``<|im_end|>``.

    PYTHONPATH=src python -m aitra.parser.ft_data --write-gold     # dev / dev_unseen gold for S5's runner
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from aitra.parser.llm_prompt import prompt_text, target_text
from aitra.paths import SYNTHETIC_DIR
from aitra.schema import LineItem, SplitInstruction

SPLITS_DIR = SYNTHETIC_DIR / "splits" / "v1"
FILES = {"train": "pairs_train.jsonl", "dev": "pairs_dev.jsonl", "dev_unseen": "pairs_dev_unseen.jsonl",
         "pending": "pending.jsonl",
         "speaker": "probes/speaker.jsonl", "shared": "probes/shared.jsonl"}  # data.splits.probe_sets
IGNORE = -100


@dataclass
class Pair:
    id: str
    items: list[LineItem]
    sentence: str
    truth: SplitInstruction
    families: list[str] = field(default_factory=list)
    verified_by: str | None = None

    @property
    def quantities(self) -> list[float]:
        return [it.quantity for it in self.items]


def pair_from_record(r: dict) -> Pair:
    qs = r.get("quantities") or [1] * len(r["items"])
    items = [LineItem(name=n, quantity=q, amount=0) for n, q in zip(r["items"], qs)]
    return Pair(r["id"], items, r["sentence"], SplitInstruction.model_validate(r["truth"]),
                list(r.get("families", [])), r.get("verified_by"))


def load_pairs(split: str, root: Path = SPLITS_DIR) -> list[Pair]:
    path = root / FILES[split]
    with path.open(encoding="utf-8") as f:
        return [pair_from_record(json.loads(line)) for line in f if line.strip()]


@dataclass
class Encoded:
    id: str
    input_ids: list[int]
    labels: list[int]

    @property
    def n_target(self) -> int:
        return sum(1 for x in self.labels if x != IGNORE)


def encode(tok, pair: Pair, instruction: str) -> Encoded:
    p = tok(prompt_text(tok, instruction, pair.sentence, pair.items), add_special_tokens=False)["input_ids"]
    t = tok(target_text(pair.truth), add_special_tokens=False)["input_ids"]
    return Encoded(pair.id, p + t, [IGNORE] * len(p) + t)


def smoke_truncate(e: Encoded, n: int, target_kept: int) -> Encoded:
    """--cpu-smoke only: an ``n``-token window around the prompt/target boundary, keeping the first
    ``target_kept`` target tokens (labels shift with the ids, so the mask stays aligned)."""
    b = next(i for i, x in enumerate(e.labels) if x != IGNORE)
    end = min(len(e.input_ids), b + target_kept)
    start = max(0, end - n)
    return Encoded(e.id, e.input_ids[start:end], e.labels[start:end])


def encode_all(tok, pairs: Iterable[Pair], instruction: str, max_len: int) -> tuple[list[Encoded], list[str]]:
    """Encoded examples within ``max_len`` tokens, and the ids dropped as too long."""
    kept, dropped = [], []
    for p in pairs:
        e = encode(tok, p, instruction)
        if len(e.input_ids) <= max_len:
            kept.append(e)
        else:
            dropped.append(p.id)
    return kept, dropped


def collate(batch: list[Encoded], pad_id: int):
    """Right-padded tensors for training: input_ids, attention_mask, labels."""
    import torch

    n = max(len(e.input_ids) for e in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), IGNORE, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, e in enumerate(batch):
        k = len(e.input_ids)
        ids[i, :k] = torch.tensor(e.input_ids)
        lab[i, :k] = torch.tensor(e.labels)
        att[i, :k] = 1
    return ids, att, lab


def gold_record(p: Pair) -> dict:
    return {"id": p.id, "split": json.loads(p.truth.model_dump_json()), "quantities": p.quantities}


def write_gold(out_dir: Path, root: Path = SPLITS_DIR) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split in ("dev", "dev_unseen"):
        path = out_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for p in load_pairs(split, root):
                f.write(json.dumps(gold_record(p), ensure_ascii=False) + "\n")
        paths[split] = path
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-gold", action="store_true")
    ap.add_argument("--out", type=Path, default=SPLITS_DIR / "gold")
    args = ap.parse_args(argv)
    if args.write_gold:
        for k, v in write_gold(args.out).items():
            print(k, v)


if __name__ == "__main__":
    main()
