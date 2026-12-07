"""Hand-written labeled sentences (Phuoc's test and dev sets): TSV loader and checker.

Columns (tab-separated, UTF-8, header row required):

    id	items	sentence	label

- ``items``: receipt lines in order, separated by `` | `` (item 1 first). A line bought more
  than once ends with its printed quantity: ``Bia Tiger x3``.
- ``label``: the short format in ``label_dsl`` (item numbers are 1-based).

Phuoc checks a file with (prints only line numbers and errors, never the sentences):

    PYTHONPATH=src python -m aitra.data.splits.labeled_tsv D:/AiTraData/real/sentences/test_sentences.tsv

Claude sessions never run this on the test file; only the Gate 3 eval script loads it.
"""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from aitra.data.splits.label_dsl import LabelError, parse_label
from aitra.schema import SplitInstruction

COLUMNS = ["id", "items", "sentence", "label"]
_QTY_RE = re.compile(r"^(?P<name>.*\S)\s+[xX×]\s*(?P<q>\d+(?:[.,]\d+)?)$")


def parse_item(cell: str) -> tuple[str, float]:
    """'Bia Tiger x3' → ('Bia Tiger', 3.0); 'Phở bò' → ('Phở bò', 1.0)."""
    m = _QTY_RE.match(cell.strip())
    if not m:
        return cell.strip(), 1.0
    return m.group("name"), float(m.group("q").replace(",", "."))


@dataclass
class LabeledSentence:
    id: str
    items: list[str]
    quantities: list[float]
    sentence: str
    label: SplitInstruction


def _rows(path: Path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = [h.strip().lower() for h in next(reader, [])]
        if header[:4] != COLUMNS:
            raise LabelError(f"header must be: {' | '.join(COLUMNS)}")
        for lineno, row in enumerate(reader, 2):
            if not any(c.strip() for c in row):
                continue
            yield lineno, row


def _parse_row(row: list[str]) -> LabeledSentence:
    if len(row) < 4:
        raise LabelError(f"expected 4 columns, got {len(row)}")
    rid, items_s, sentence, label = (c.strip() for c in row[:4])
    parsed = [parse_item(x) for x in items_s.split("|") if x.strip()]
    items = [n for n, _ in parsed]
    quantities = [q for _, q in parsed]
    if not rid or not items or not sentence:
        raise LabelError("empty id, items or sentence")
    return LabeledSentence(rid, items, quantities, sentence, parse_label(label, len(items), quantities))


def load_labeled_tsv(path: Path) -> list[LabeledSentence]:
    out, seen = [], set()
    for lineno, row in _rows(path):
        try:
            ls = _parse_row(row)
        except (LabelError, ValueError) as e:
            raise LabelError(f"line {lineno}: {e}") from e
        if ls.id in seen:
            raise LabelError(f"line {lineno}: duplicate id")
        seen.add(ls.id)
        out.append(ls)
    return out


def check(path: Path) -> int:
    errors, n, seen = 0, 0, set()
    for lineno, row in _rows(path):
        n += 1
        try:
            ls = _parse_row(row)
            if ls.id in seen:
                raise LabelError("duplicate id")
            seen.add(ls.id)
        except (LabelError, ValueError) as e:
            errors += 1
            print(f"line {lineno}: {e}")
    print(f"{n} rows, {errors} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(check(Path(sys.argv[1])))
