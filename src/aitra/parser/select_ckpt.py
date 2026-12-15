"""FT-1 checkpoint selection on synthetic dev (parser-ft-plan.md, "Checkpoint selection").

    PYTHONPATH=src python -m aitra.parser.select_ckpt --eval <S5 runner JSON with systems ep1 and ep2> \\
        --ep1 <epoch-1 checkpoint> --ep2 <epoch-2 checkpoint> --out <selected.json>

The epoch-end checkpoint with the higher dev exact match; a tie goes to epoch 2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from aitra.provenance import provenance


def select(result: dict) -> str:
    """'ep1' or 'ep2' from a runner result on the full dev split."""
    if result["component"] != "parser" or result["real_test_set"]:
        raise SystemExit("selection uses the synthetic dev split only")
    if any(result["missing_predictions"][k] for k in ("ep1", "ep2")):
        raise SystemExit(f"incomplete predictions: {result['missing_predictions']}")
    em = {k: result["systems"][k]["exact_match"]["value"] for k in ("ep1", "ep2")}
    return "ep1" if em["ep1"] > em["ep2"] else "ep2"


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--ep1", type=Path, required=True)
    ap.add_argument("--ep2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    for ep, path in (("ep1", args.ep1), ("ep2", args.ep2)):  # epoch-end checkpoints, in the right order
        st = json.loads((path / "state.json").read_text(encoding="utf-8"))
        if not st["epoch_end"] or st["epoch"] != int(ep[2]) - 1:
            raise SystemExit(f"{path} is not the end of epoch {ep[2]}: {st}")
    result = json.loads(args.eval.read_text(encoding="utf-8"))
    chosen = select(result)
    path = getattr(args, chosen)
    out = {
        "rule": "higher synthetic-dev exact match; a tie goes to epoch 2",
        "dev_exact_match": {k: result["systems"][k]["exact_match"] for k in ("ep1", "ep2")},
        "n": result["n_units"],
        "selected": chosen,
        "checkpoint": path.as_posix(),
        "adapter_sha256": hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest(),
        "provenance": provenance({k: str(v) for k, v in vars(args).items()}, 1211),
    }
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"selected {chosen}: {out['checkpoint']}")
    return out


if __name__ == "__main__":
    main()
