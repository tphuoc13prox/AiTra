"""Checks behind scripts/e2e.ps1: when the end-to-end chain may start, resume or score (ADR-0003 sections 4 and 7).
Same idea as gate2_guard.py and gate3_guard.py, for the whole pipeline on the batch A bills that have a sentence.

    lock    write ``<predictions>/_chain.json`` and ``ids.txt`` at the first start; later starts must match exactly
    status  does ``e2e.jsonl`` have a line for every bill, and was it finished with the locked settings?

Bills: the scored ids of the manifest whose label has a sentence and a split (the same rule as the runner), which
must be exactly the manifest's ``sentence_by`` list. Adapters: the reader of Gate 2 and the parser of Gate 3, by
hash. Prints counts and reasons only, never a prediction and never how many of them are valid.

Exit codes: lock 0 = go, 2 = refused, 3 = already scored. status 0 = complete, 1 = not complete, 2 = refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate2_guard import Refused, src_tree  # noqa: E402

from aitra.eval.labels import LabelRecord  # noqa: E402
from aitra.eval.looklog import LOOK_LOG, previous_runs  # noqa: E402
from aitra.eval.manifest import load_manifest  # noqa: E402
from aitra.paths import REPO_ROOT, RESULTS_DIR  # noqa: E402
from aitra.reader.infer import _dir_sha256  # noqa: E402

RESULT = RESULTS_DIR / "e2e" / "e2e.json"
STATE = "_chain.json"
OUT = "e2e.jsonl"
PARSER_ADAPTER = Path(__file__).with_name("gate3_adapter.json")  # the parser that passed Gate 3
PARSER_FILES = ("adapter_model.safetensors", "adapter_config.json")


def e2e_ids(manifest: dict, labels: Path) -> list[str]:
    """Scored ids whose label has a sentence and a split; must equal the manifest's sentence_by list."""
    ids = []
    for i in manifest["ids"]:
        lab = LabelRecord.model_validate_json((labels / f"{i}.json").read_text(encoding="utf-8"))
        if not lab.exclude and lab.sentence and lab.split is not None:
            ids.append(i)
    listed = sorted(manifest.get("sentence_by") or {})
    if sorted(ids) != listed:
        raise Refused(f"{len(ids)} labels have a sentence and split, the manifest lists {len(listed)}")
    return ids


def build_state(manifest_path: Path, labels: Path, commit: str, reader_adapter: Path, reader_sha256: str,
                chains: dict[str, str], parser_json: Path = PARSER_ADAPTER) -> dict:
    m = load_manifest(manifest_path)
    sha = _dir_sha256(reader_adapter) if reader_adapter.is_dir() else None
    if sha != reader_sha256:
        raise Refused(f"reader adapter {reader_adapter} is {'missing' if sha is None else 'not the frozen checkpoint'}")
    frozen = json.loads(parser_json.read_text(encoding="utf-8"))
    files = {n: Path(frozen["adapter"]) / n for n in PARSER_FILES}
    if not all(p.is_file() for p in files.values()):
        raise Refused(f"parser adapter {frozen['adapter']} is missing")
    psha = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in files.items()}
    if psha != {n: frozen[n] for n in PARSER_FILES}:
        raise Refused(f"parser adapter {frozen['adapter']} does not match the hashes in {parser_json.name}")
    return {"batch": m["batch"], "list_sha256": m["list_sha256"], "ids": e2e_ids(m, labels),
            "reader_adapter": str(reader_adapter), "reader_adapter_sha256": sha,
            "parser_adapter": frozen["adapter"], "parser_adapter_sha256": psha, "chains": chains,
            "src_tree": src_tree(commit), "checkout": str(REPO_ROOT)}


def lock(pred: Path, state: dict, look_log: Path = LOOK_LOG) -> str:
    """"started" or "resumed"; raises Refused. Writes the state file and ids.txt on the first start only."""
    if previous_runs("e2e", "eval:e2e", look_log):  # a finished result is handled by the caller
        raise Refused("the look log has an e2e eval:e2e row but there is no result file: scoring started and "
                      "crashed. Tell the coordinator; only they decide on --rerun-reason")
    path = pred / STATE
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if diff := sorted(k for k in state.keys() | old.keys() if state.get(k) != old.get(k)):
            raise Refused(f"not the same run as {path}: {', '.join(diff)} differ. Nothing was started")
        return "resumed"
    if used := [p.name for p in pred.glob("e2e.*")]:
        raise Refused(f"{pred} has predictions that this chain did not make: {', '.join(used)}")
    if logged := previous_runs("e2e", "predict:e2e", look_log):
        raise Refused(f"the look log already has {len(logged)} e2e predict:e2e rows, but {path} is missing")
    pred.mkdir(parents=True, exist_ok=True)
    (pred / "ids.txt").write_text("".join(i + "\n" for i in state["ids"]), encoding="utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return "started"


def status(pred: Path) -> tuple[str, int, int]:
    """("complete" | "interrupted" | "not started", bills written, bills). Raises Refused when the finished run
    used other settings."""
    state = json.loads((pred / STATE).read_text(encoding="utf-8"))
    want = state["ids"]
    if [x for x in (pred / "ids.txt").read_text(encoding="utf-8").splitlines() if x] != want:
        raise Refused("ids.txt does not match the locked ids")
    out, meta = pred / OUT, pred / "e2e.meta.json"
    if not out.is_file():
        return "not started", 0, len(want)
    got = set()
    for line in out.read_text(encoding="utf-8").splitlines():
        try:
            got.add(json.loads(line)["id"])
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    if extra := got - set(want):
        raise Refused(f"{OUT} has {len(extra)} ids that are not locked")
    if got != set(want) or not meta.is_file():
        return "interrupted", len(got), len(want)
    c = json.loads(meta.read_text(encoding="utf-8"))["provenance"]["config"]
    chains = {k: v.split(",") for k, v in state["chains"].items()}
    if (c["ids"] != len(want) or c["reader_adapter_env"] != state["reader_adapter"]
            or c["parser_adapter_env"] != state["parser_adapter"]
            or c["chains"]["reader"] != chains["reader"] or c["chains"]["parser"][:len(chains["parser"])] != chains["parser"]):
        raise Refused(f"{meta.name} was written with other settings than the locked ones")
    return "complete", len(got), len(want)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["lock", "status"])
    ap.add_argument("--pred", type=Path, required=True, help="predictions folder of the run")
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--commit")
    ap.add_argument("--reader-adapter", type=Path)
    ap.add_argument("--reader-sha256")
    ap.add_argument("--reader-chain", default="vlm,ocr")
    ap.add_argument("--parser-chain", default="llm")
    args = ap.parse_args(argv)
    try:
        if args.action == "lock":
            if RESULT.exists():
                print(f"already scored: {RESULT}")
                return 3
            state = build_state(args.manifest, args.labels, args.commit, args.reader_adapter, args.reader_sha256,
                                {"reader": args.reader_chain, "parser": args.parser_chain})
            print(f"{lock(args.pred, state)}: {len(state['ids'])} bills, batch {state['batch']}")
            return 0
        how, have, n = status(args.pred)
        print(f"pipeline: {how}, {have} of {n} bills written")
        return 0 if how == "complete" else 1
    except Refused as e:
        print(f"REFUSED: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
