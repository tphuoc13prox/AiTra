"""Checks behind scripts/gate3.ps1: when the Gate 3 chain may start, resume or score (ADR-0003 section 4,
amendment 2026-12-14c). Same idea as gate2_guard.py, for the split parsers and batch S.

    lock    write ``<predictions>/_chain.json`` at the first start; later starts must match it exactly
    status  is a system's prediction file complete and made with the locked settings?
    reset   move an interrupted system's partial files to ``partial/`` (never deleted), so it starts from zero

Prints counts of sentences and reasons only, never a prediction and never how many of them are valid.

Exit codes: lock 0 = go, 2 = refused, 3 = all done, 4 = scored, breakdown missing. status 0 = complete,
1 = not started or interrupted, 2 = refused. reset 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate2_guard import Refused, src_tree  # noqa: E402

from aitra.eval.looklog import LOOK_LOG, previous_runs  # noqa: E402
from aitra.eval.manifest import load_manifest  # noqa: E402
from aitra.parser.model import load_config  # noqa: E402
from aitra.paths import REPO_ROOT, RESULTS_DIR  # noqa: E402

RESULT = RESULTS_DIR / "gate3-parser" / "parser.json"
BY_NAME = RESULT.with_name("by-name.json")
STATE = "_chain.json"
ADAPTER = Path(__file__).with_name("gate3_adapter.json")  # path and hashes of the candidate, also read by gate3.ps1
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
# system name in the runner -> prediction file stem, --system of aitra.parser.infer, max_new_tokens (None = config)
SYSTEMS = {"finetuned": ("ft", "llm", None), "zeroshot": ("zs", "llm", 512),
           "rules": ("rules", "rules", None), "rules_v3": ("rules_v3", "rules-v3", None)}


def row_ids(tsv: Path) -> list[str]:
    """The id column only (header and blank lines skipped), as the manifest counts them."""
    lines = [x for x in tsv.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    return [x.split("\t", 1)[0].strip() for x in lines[1:]]


def build_state(manifest_path: Path, tsv: Path, commit: str, adapter_json: Path = ADAPTER) -> dict:
    m = load_manifest(manifest_path)
    ids = row_ids(tsv)
    if len(set(ids)) != len(ids) or len(ids) != m["counts"]["sentence_rows"]:
        raise Refused(f"{len(set(ids))} different ids in the file, {m['counts']['sentence_rows']} rows in the manifest")
    frozen = json.loads(adapter_json.read_text(encoding="utf-8"))
    adapter = Path(frozen["adapter"])
    files = {n: adapter / n for n in ADAPTER_FILES}
    if not all(p.is_file() for p in files.values()):
        raise Refused(f"adapter {adapter} is missing")
    sha = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in files.items()}
    if sha != {n: frozen[n] for n in ADAPTER_FILES}:
        raise Refused(f"adapter {adapter} does not match the hashes in {adapter_json.name}")
    cfg = load_config()
    return {"batch": m["batch"], "list_sha256": m["list_sha256"], "ids": ids, "tsv": str(tsv),
            "adapter": frozen["adapter"],
            "adapter_sha256": sha, "src_tree": src_tree(commit), "model_id": cfg["model_id"], "revision": cfg["revision"],
            "decode": cfg["decode"], "memory_cap_gib": cfg["memory_cap_gib"], "checkout": str(REPO_ROOT)}


def lock(pred: Path, state: dict, look_log: Path = LOOK_LOG) -> str:
    """"started" or "resumed"; raises Refused. Writes the state file on the first start only."""
    if previous_runs("gate3", "eval:parser", look_log):  # finished results are handled by the caller
        raise Refused("the look log has a gate3 eval:parser row but there is no result file: scoring started and "
                      "crashed. Tell the coordinator; only they decide on --rerun-reason")
    path = pred / STATE
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if diff := sorted(k for k in state.keys() | old.keys() if state.get(k) != old.get(k)):
            raise Refused(f"not the same run as {path}: {', '.join(diff)} differ. Nothing was started")
        return "resumed"
    if used := [p.name for stem, _, _ in SYSTEMS.values() for p in pred.glob(f"{stem}.*")]:
        raise Refused(f"{pred} has predictions that this chain did not make: {', '.join(used)}")
    if logged := previous_runs("gate3", "predict:parser", look_log):
        raise Refused(f"the look log already has {len(logged)} gate3 predict:parser rows, but {path} is missing")
    pred.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return "started"


def status(pred: Path, system: str) -> tuple[str, int, int]:
    """("complete" | "interrupted" | "not started", predictions present, sentences). Raises Refused when a
    finished run used other settings."""
    state = json.loads((pred / STATE).read_text(encoding="utf-8"))
    stem, infer_name, max_new = SYSTEMS[system]
    out, meta = pred / f"{stem}.jsonl", pred / f"{stem}.meta.json"
    want = state["ids"]
    if not out.is_file():
        return "not started", 0, len(want)
    got = []
    for line in out.read_text(encoding="utf-8").split("\n"):
        try:
            got.append(json.loads(line)["id"])
        except (ValueError, KeyError, TypeError):  # a line cut by a crash, or the empty end
            continue
    if extra := len(set(got) - set(want)):
        raise Refused(f"{system}: {extra} predictions for ids that are not in the batch")
    if sorted(got) != sorted(want) or (infer_name == "llm" and not meta.is_file()):  # the rules write no meta
        return "interrupted", len(set(got)), len(want)
    if infer_name == "llm":
        m = json.loads(meta.read_text(encoding="utf-8"))
        if not (m["adapter"] == (state["adapter"] if system == "finetuned" else "none") and m["n"] == m["done"] == len(want)
                and m["tsv"] == state["tsv"]
                and m["batch_size"] == state["decode"]["batch_size"]
                and m["max_new_tokens"] == (max_new or state["decode"]["max_new_tokens"])
                and not m["cpu_smoke"] and not m["limit"] and not m["stopped_early_by_time"]):
            raise Refused(f"{system}: {meta} was made with other settings than the locked ones")
    return "complete", len(got), len(want)


def reset(pred: Path, system: str) -> list[str]:
    """Move a partial run aside. The files keep their content and nobody opens them."""
    if status(pred, system)[0] == "complete":
        raise Refused(f"{system} is complete and is never predicted again")
    moved = []
    for p in sorted(pred.glob(f"{SYSTEMS[system][0]}.*")):
        if p.is_file():
            (pred / "partial").mkdir(exist_ok=True)
            n = 1
            while (dest := pred / "partial" / f"{n}-{p.name}").exists():
                n += 1
            p.rename(dest)
            moved.append(dest.name)
    return moved


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["lock", "status", "reset"])
    ap.add_argument("--pred", type=Path, required=True, help="predictions folder of the gate")
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--sentences", type=Path)
    ap.add_argument("--commit")
    ap.add_argument("--system", choices=list(SYSTEMS))
    args = ap.parse_args(argv)
    try:
        if args.action == "lock":
            if RESULT.exists():
                print(f"already scored: {RESULT}" + ("" if BY_NAME.exists() else "; only the breakdown by name is missing"))
                return 3 if BY_NAME.exists() else 4
            state = build_state(args.manifest, args.sentences, args.commit)
            print(f"{lock(args.pred, state)}: {len(state['ids'])} sentences, batch {state['batch']}")
            return 0
        if args.action == "reset":
            print(f"{args.system}: {len(reset(args.pred, args.system))} partial files set aside")
            return 0
        how, have, n = status(args.pred, args.system)
        print(f"{args.system}: {how}, {have} of {n} predictions present")
        return 0 if how == "complete" else 1
    except Refused as e:
        print(f"REFUSED: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
