"""Informational P4 diagnosis for Gate 1 (CPU only; no training, no GPU, not part of the gate table).

Asked by the coordinator on 2026-12-08 after P4 failed in every run. It separates
"learning, but slower than the 50% threshold" from "a bug" (labels misaligned, LoRA not attached,
lr not applied), using the existing result JSONs, the step-25 resume-check adapters and the
tokenizers/processors only.

    PYTHONPATH=src python experiments/gate1_vlm_qlora_fit/diagnose_p4.py > D:/AiTraData/scratch/gate1-p4-diagnosis.md
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as g1  # noqa: E402

from aitra.paths import CHECKPOINTS_DIR, RESULTS_DIR  # noqa: E402

DIR = RESULTS_DIR / "gate1-vlm-qlora-fit"


def slope(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def curve_section(run: str) -> None:
    d = json.loads((DIR / f"{run}.json").read_text(encoding="utf-8"))
    steps = d["log"]["steps"]
    loss = [s["loss"] for s in steps]
    gn = [s["grad_norm"] for s in steps]
    print(f"\n#### `{run}`\n")
    print(f"- Trainable LoRA parameters: {d['log']['modules']['trainable_params']:,}")
    blocks = [statistics.mean(loss[i:i + 5]) for i in range(0, len(loss), 5)]
    print("- Mean loss per 5-step block (steps 1–5, 6–10, …): " + ", ".join(f"{b:.3f}" for b in blocks))
    s_late = slope(list(range(26, 51)), loss[25:50])
    print(f"- Linear slope of loss over steps 26–50: {s_late:+.4f} per step "
          f"({s_late * 25:+.3f} over those 25 steps)")
    # Same example seen at steps e+1, e+9, ..., so example difficulty cancels out.
    visits = {e: [s["loss"] for s in steps if s["example"] == e] for e in range(8)}
    first = statistics.mean(v[0] for v in visits.values())
    last = statistics.mean(v[-1] for v in visits.values())
    second_last = statistics.mean(v[-2] for v in visits.values())
    print(f"- Same-example loss, mean over the 8 examples: first visit {first:.3f}, "
          f"second-to-last visit {second_last:.3f}, last visit {last:.3f} "
          f"(last / first = {last / first:.3f}; {len(visits[0])}–{len(visits[7])} visits each)")
    print(f"- Grad norm (LoRA params): step 1 {gn[0]:.3f}, median 2–10 {statistics.median(gn[1:10]):.3f}, "
          f"median 41–50 {statistics.median(gn[40:50]):.3f}; non-zero and finite in all "
          f"{sum(1 for x in gn if x > 0 and x == x)} / {len(gn)} steps")


def lora_b_norms(run_dir: Path) -> None:
    from safetensors.torch import load_file

    ckpt = run_dir / "step-25" / "adapter_model.safetensors"
    if not ckpt.exists():
        print(f"- {run_dir.name}: no step-25 adapter found")
        return
    sd = load_file(str(ckpt))
    a = [v.float().norm().item() for k, v in sd.items() if "lora_A" in k]
    b = [v.float().norm().item() for k, v in sd.items() if "lora_B" in k]
    nz = sum(1 for x in b if x > 0)
    print(f"- `{run_dir.name}` step-25 adapter: {len(b)} LoRA B matrices, all zero at step 0 by PEFT init; "
          f"at step 25 {nz}/{len(b)} are non-zero, Frobenius norm median {statistics.median(b):.4f} "
          f"(min {min(b):.4f}, max {max(b):.4f}); LoRA A median {statistics.median(a):.3f}. "
          f"Module names start with `{next(iter(sd)).rsplit('.lora_', 1)[0]}`.")


def target_entropy_section() -> None:
    """How much of the 768-token target is random content (digits drawn by the seeded rng)."""
    from transformers import AutoTokenizer

    m = g1.MODELS["qwen2vl"]
    tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"])
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    rng = random.Random(g1.SEED)
    fracs = []
    for _ in range(g1.N_EXAMPLES):
        g1.make_image(rng)  # keep the rng stream identical to run.py
        ids = g1.make_target_ids(tok, rng, 768, eos)
        pieces = tok.convert_ids_to_tokens(ids)
        fracs.append(sum(1 for p in pieces if any(ch.isdigit() for ch in p)) / len(ids))
    f = statistics.mean(fracs)
    print(f"- Share of target tokens that contain digits (item IDs, quantities, prices, totals, mostly "
          f"drawn at random by the seeded generator): {f:.1%} (Qwen tokenizer, per example "
          f"{min(fracs):.1%}–{max(fracs):.1%}). Qwen tokenizers split numbers into single digits.")
    print(f"- A random decimal digit costs ln 10 ≈ 2.30 nats until it is memorised. If only a third of "
          f"those digit tokens were still unpredictable, they alone would add ≈ {f / 3 * 2.302585:.2f} nats "
          f"to the mean loss, against a P4 target of ≤ 0.5 × the step 1–5 mean.")
    print("  (This is an estimate from token counts; no per-token loss was measured.)")


def label_alignment_section() -> None:
    """Rebuild the Qwen2-VL inputs exactly as run.py does (processor only, no weights) and check labels."""
    from transformers import AutoProcessor

    cfg = g1.build_config("qwen2vl", "primary", 50)
    r = g1.Runner.__new__(g1.Runner)
    r.cfg = cfg
    r.processor = AutoProcessor.from_pretrained(cfg["model_id"], revision=cfg["revision"],
                                                min_pixels=cfg["image"]["min_pixels"],
                                                max_pixels=cfg["image"]["max_pixels"])
    r.tokenizer = r.processor.tokenizer
    r.eos_id = r.tokenizer.convert_tokens_to_ids("<|im_end|>")
    rng = random.Random(g1.SEED)
    img = g1.make_image(rng)
    target = g1.make_target_ids(r.tokenizer, rng, cfg["target_tokens"], r.eos_id)
    ex = r._qwen2vl_example(img, target)
    ids, labels = ex["input_ids"][0], ex["labels"][0]
    tgt = (labels != -100).nonzero(as_tuple=True)[0]
    ok_match = bool((labels[tgt] == ids[tgt]).all())
    contiguous = bool((tgt[1:] - tgt[:-1] == 1).all()) and int(tgt[-1]) == len(ids) - 1
    before = r.tokenizer.decode(ids[int(tgt[0]) - 3:int(tgt[0])])
    first = r.tokenizer.decode(ids[int(tgt[0]):int(tgt[0]) + 8])
    print(f"- Qwen2-VL example 0 rebuilt on CPU: {len(tgt)} supervised positions, labels equal input ids "
          f"there: {ok_match}; supervised span is contiguous and ends at the last token: {contiguous}.")
    print(f"- The loss uses hidden state t-1 to predict label t (`hidden[0, tgt - 1]`), the standard shift. "
          f"Last prompt tokens: {before!r}; first supervised tokens: {first!r}; last supervised token: "
          f"{r.tokenizer.decode(ids[-1:])!r}.")
    print("- Vintern builds labels with the same code path (`[-100] * len(prompt_ids) + target_ids`) and the "
          "same loss function.")


def main() -> None:
    torch.set_grad_enabled(False)
    print("### P4 diagnosis (informational, CPU only, does not change the gate table)\n")
    print("#### Loss curves, LoRA parameters and gradients (from the result JSONs)")
    for run in ("vintern-primary", "qwen2vl-primary", "qwen2vl-retry2"):
        if (DIR / f"{run}.json").exists():
            curve_section(run)
    print("\n#### Did the LoRA weights change? (step-25 adapters saved by the resume check)\n")
    for name in ("vintern-primary", "qwen2vl-primary"):
        lora_b_norms(CHECKPOINTS_DIR / "gate1" / name)
    print("\n#### Are the labels aligned? (CPU rebuild of the inputs)\n")
    label_alignment_section()
    print("\n#### How much of the target is learnable in 50 steps?\n")
    target_entropy_section()


if __name__ == "__main__":
    main()
