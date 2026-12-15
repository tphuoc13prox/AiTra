"""Checks behind scripts/gate2.ps1: when the Gate 2 chain may start, resume or score (ADR-0003 section 4).

    python scripts/gate2_guard.py lock   ...   # before any prediction; again at every resume
    python scripts/gate2_guard.py status ... --system finetuned

``lock`` writes ``<predictions>/_chain.json`` on the first start: manifest, adapter, code, instruction and
checkout. Every later start must match it exactly, so a resumed run is the same run. ``status`` says whether
a system has a complete set of predictions made with the locked settings.

Prints ids' counts and reasons only, never a prediction and never how many of them are valid (that is a
metric, and nothing may be known about the predictions before the one scoring call).

Exit codes: lock 0 = go, 2 = refused, 3 = already scored. status 0 = complete, 1 = not complete, 2 = refused.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from aitra.eval.looklog import LOOK_LOG, previous_runs
from aitra.eval.manifest import load_manifest
from aitra.paths import REPO_ROOT, RESULTS_DIR
from aitra.reader.config import load_config
from aitra.reader.infer import _dir_sha256, existing_prediction_ok
from aitra.reader.ocr_regex import RULE_VERSION

SYSTEMS = {"finetuned": "ft", "zeroshot": "zs", "ocr_regex": "ocr"}  # system name -> predictions folder
RESULT = RESULTS_DIR / "gate2-reader" / "reader.json"
STATE = "_chain.json"


class Refused(Exception):
    pass


def src_tree(commit: str, repo: Path = REPO_ROOT) -> str:
    r = subprocess.run(["git", "rev-parse", f"{commit}:src"], cwd=repo, capture_output=True, text=True)
    if r.returncode:
        raise Refused(f"unknown commit {commit}")
    return r.stdout.strip()


def build_state(manifest_path: Path, adapter: Path, adapter_sha256: str, commit: str) -> dict:
    manifest = load_manifest(manifest_path)
    sha = _dir_sha256(adapter) if adapter.is_dir() else None
    if sha != adapter_sha256:
        raise Refused(f"adapter {adapter} is {'missing' if sha is None else 'not the frozen checkpoint'}")
    cfg = load_config()
    return {"batch": manifest["batch"], "list_sha256": manifest["list_sha256"], "n_ids": len(manifest["ids"]),
            "adapter": str(adapter), "adapter_sha256": sha, "src_tree": src_tree(commit),
            "instruction_sha256": cfg["instruction_sha256"], "budget": cfg["budget"], "decoding": cfg["decoding"],
            "ocr_rules": RULE_VERSION, "checkout": str(REPO_ROOT)}


def lock(pred: Path, state: dict, look_log: Path = LOOK_LOG) -> str:
    """"started" or "resumed"; raises Refused. Writes the state file on the first start only."""
    if previous_runs("gate2", "eval:reader", look_log):  # the result itself is checked by the caller
        raise Refused("the look log has a gate2 eval:reader row but there is no result file: scoring started and "
                      "crashed. Tell the coordinator; only they decide on --rerun-reason")
    path = pred / STATE
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if diff := sorted(k for k in state.keys() | old.keys() if state.get(k) != old.get(k)):
            raise Refused(f"not the same run as {path}: {', '.join(diff)} differ. Nothing was started")
        return "resumed"
    if used := [d for d in SYSTEMS.values() if (pred / d).is_dir() and any((pred / d).iterdir())]:
        raise Refused(f"{pred} has predictions that this chain did not make: {', '.join(used)}")
    if logged := previous_runs("gate2", "predict:reader", look_log):
        raise Refused(f"the look log already has {len(logged)} gate2 predict:reader rows, but {path} is missing")
    pred.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return "started"


def status(pred: Path, system: str) -> tuple[bool, int, int]:
    """(complete, predictions present, ids wanted). Raises Refused if a run used other settings."""
    state = json.loads((pred / STATE).read_text(encoding="utf-8"))
    ids = [x for x in (pred / "ids.txt").read_text(encoding="utf-8").split("\n") if x]
    if len(ids) != state["n_ids"]:
        raise Refused(f"ids.txt has {len(ids)} ids, the manifest has {state['n_ids']}")
    out = pred / SYSTEMS[system]
    have = sum(existing_prediction_ok(out, i) for i in ids)
    meta = out / "_run.jsonl"  # written when a run reaches its end
    runs = [json.loads(x) for x in meta.read_text(encoding="utf-8").splitlines() if x] if meta.is_file() else []
    for r in runs:
        c = r["provenance"]["config"]
        if system == "ocr_regex":
            ok = c["rule_version"] == state["ocr_rules"] and c["gpu"] is False and not c["device"]["boxes_from_cache"]
        else:
            ok = (c["adapter_sha256"] == (state["adapter_sha256"] if system == "finetuned" else None)
                  and c["batch_size"] == 1 and c["n"] == len(ids)
                  and all(c[k] == state[k] for k in ("budget", "decoding", "instruction_sha256")))
        if not ok:
            raise Refused(f"{system}: a run in {meta} used other settings than the locked ones")
    return bool(runs) and have == len(ids), have, len(ids)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["lock", "status"])
    ap.add_argument("--pred", type=Path, required=True, help="predictions folder of the gate")
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--adapter-sha256")
    ap.add_argument("--commit")
    ap.add_argument("--system", choices=list(SYSTEMS))
    args = ap.parse_args(argv)
    try:
        if args.action == "lock":
            if RESULT.exists():
                print(f"already scored: {RESULT}")
                return 3
            state = build_state(args.manifest, args.adapter, args.adapter_sha256, args.commit)
            print(f"{lock(args.pred, state)}: {state['n_ids']} ids, batch {state['batch']}")
            return 0
        complete, have, n = status(args.pred, args.system)
        print(f"{args.system}: {have} of {n} predictions present, {'complete' if complete else 'not complete'}")
        return 0 if complete else 1
    except Refused as e:
        print(f"REFUSED: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
