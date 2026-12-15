"""Cut gold and predictions to the 100-id dev sample for S5's runner (plan amendment 2026-12-12).

    PYTHONPATH=src python experiments/reader_ft/zeroshot_sample_inputs.py --out D:/AiTraData/reader/zs-sample

Writes gold.jsonl (with ``source`` = synth-v1 / synth-v2, so the runner also reports each set) and one
JSONL per system. Stops if any sampled id lacks a prediction file: an image that was never run must not
be scored as a model failure. Synthetic dev only.
"""

import argparse
import json
from pathlib import Path

from aitra.paths import DATA_ROOT, RESULTS_DIR
from aitra.reader.data import DEV_GOLDS

PRED = DATA_ROOT / "reader" / "pred"
SYSTEMS = {
    "finetuned": {"v1": "ft-dev-v1", "v2": "ft-dev-v2"},
    "zeroshot": {"v1": "zs-dev", "v2": "zs-dev-v2"},
    "ocr_regex": {"v1": "ocr-dev", "v2": "ocr-dev-v2"},
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--systems", nargs="+", choices=list(SYSTEMS), default=list(SYSTEMS))
    args = ap.parse_args()
    ids = (RESULTS_DIR / "reader-ft" / "zeroshot-dev-sample.txt").read_text(encoding="utf-8").split()
    gold, where = {}, {}
    for d, path in DEV_GOLDS.items():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            gold[r["id"]], where[r["id"]] = {**r, "source": f"synth-{d}"}, d
    args.out.mkdir(parents=True, exist_ok=True)

    def write(name: str, records: list[dict]) -> None:
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        (args.out / f"{name}.jsonl").write_text(text, encoding="utf-8")
        print(f"{name}: {len(records)} records")

    write("gold", [gold[i] for i in ids])
    for name in args.systems:
        paths = [PRED / SYSTEMS[name][where[i]] / f"{i}.json" for i in ids]
        missing = [p.stem for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} of {len(ids)} predictions missing, e.g. {missing[:3]}")
        write(name, [json.loads(p.read_text(encoding="utf-8")) for p in paths])
