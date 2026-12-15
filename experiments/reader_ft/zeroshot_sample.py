"""Draw the 100-image dev sample for zero-shot (plan amendment 2026-12-12).

    PYTHONPATH=src python experiments/reader_ft/zeroshot_sample.py

50 ids from v1 dev, then 50 from v2 dev. Per set: sort the full dev id list, then
``random.Random(SEED).sample(ids, 50)``, written sorted. Reads the split files only, never predictions.
"""

import hashlib
import random

from aitra.paths import DATA_ROOT, RESULTS_DIR
from aitra.reader.data import DATASETS

SEED = 20261212
N_PER_SET = 50
OUT = RESULTS_DIR / "reader-ft" / "zeroshot-dev-sample.txt"


def draw(dataset: str) -> list[str]:
    ids = (DATASETS[dataset] / "splits" / "dev.txt").read_text(encoding="utf-8").split()
    return sorted(random.Random(SEED).sample(sorted(ids), N_PER_SET))


if __name__ == "__main__":
    parts = {d: draw(d) for d in ("v1", "v2")}
    text = "".join(f"{i}\n" for ids in parts.values() for i in ids)
    OUT.write_bytes(text.encode("utf-8"))
    print(f"wrote {OUT}, sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    zs = DATA_ROOT / "reader" / "pred" / "zs-dev"
    print("v1 ids with a zero-shot prediction on disk:", sum((zs / f"{i}.json").exists() for i in parts["v1"]))
