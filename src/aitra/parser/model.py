"""Config, GPU guards and model loading for the LLM split parser (parser-ft-plan.md).

Every GPU job calls ``gpu_guard`` first: no other python compute process on the GPU, then the
per-process memory cap of 4.50 GiB (coordinator decision 2026-12-11, same as S1).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from aitra.hf_cache import cached

CONFIG_PATH = Path(__file__).with_name("ft_config.json")
GIB = 1024**3

# --cpu-smoke knobs (coordinator 2026-12-11): code paths only, never a result. They live here, not in
# ft_config.json, and are read only inside ``if cpu_smoke`` branches, so the real config (and its hash)
# cannot pick them up; a test checks that ft_config.json has none of these keys.
CPU_SMOKE = {
    "dtype": "float32",       # bf16 matmuls on the CPU are far too slow; no NF4 (bitsandbytes 4-bit needs CUDA)
    "threads": 2,             # leave the CPU to S1's training
    "truncate_to": 64,        # tokens per training example ...
    "target_tokens_kept": 16,  # ... of which the first 16 target tokens, so the label mask is exercised
    "batch": 1,               # one example per optimiser step
    "n_examples": 4,          # the longest train examples (before truncation)
}


def device() -> str:
    """cuda:0 when CUDA is visible; cpu only in --cpu-smoke runs (the real runs call gpu_guard first,
    which fails without CUDA, so they can never fall back to the CPU silently)."""
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def cuda_peak() -> dict[str, float | None]:
    import torch

    if not torch.cuda.is_available():
        return {"max_reserved_gib": None, "max_allocated_gib": None}
    return {"max_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
            "max_allocated_gib": torch.cuda.max_memory_allocated() / GIB}


def cuda_sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def other_gpu_python(own_pid: int | None = None) -> list[str]:
    """Python compute processes on the GPU other than this one (nvidia-smi)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    own = str(own_pid or os.getpid())
    return [ln.strip() for ln in out.splitlines() if "python" in ln.lower() and ln.split(",")[0].strip() != own]


def gpu_guard(cap_gib: float) -> dict[str, Any]:
    """Refuse to start next to another python GPU job, then cap this process's CUDA memory."""
    others = other_gpu_python()
    if others:
        raise SystemExit(f"GPU BUSY: another python compute process is running: {others}")
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    frac = min(1.0, cap_gib * GIB / total)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    free, _ = torch.cuda.mem_get_info()
    return {"cap_gib": cap_gib, "fraction": round(frac, 4), "total_gib": round(total / GIB, 3),
            "free_gib_at_start": round(free / GIB, 3)}


def load_tokenizer(cfg: dict[str, Any]):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"],
                                        **cached(cfg["model_id"], cfg["revision"]))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base(cfg: dict[str, Any], cpu_smoke: bool = False):
    """NF4 4-bit base, double quantization, bf16 compute (lm_head stays unquantized).

    ``cpu_smoke``: float32 on the CPU without quantization (CPU_SMOKE), only to exercise the code
    paths; never used for a result.
    """
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if cpu_smoke:
        torch.set_num_threads(CPU_SMOKE["threads"])
        return AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["revision"],
                                                    dtype=getattr(torch, CPU_SMOKE["dtype"]),
                                                    device_map={"": "cpu"}, attn_implementation="sdpa",
                                                    **cached(cfg["model_id"], cfg["revision"]))

    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["revision"], quantization_config=q,
                                                dtype=torch.bfloat16, device_map={"": 0},
                                                attn_implementation="sdpa", **cached(cfg["model_id"], cfg["revision"]))


def prepare_for_training(model, lora: dict[str, Any], kbit: bool = True):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if kbit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    else:  # cpu smoke: same checkpointing, no k-bit preparation
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    cfg = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                     target_modules=lora["target_modules"], task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def target_loss(model, input_ids, attention_mask, labels):
    """Mean over examples of each example's mean target-token cross-entropy.

    The LM head runs only at positions that predict a target token, so the full
    (batch x seq x vocab) logits are never built.
    """
    import torch
    import torch.nn.functional as F

    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = inner.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    shift = labels[:, 1:]
    mask = shift != -100
    h = hidden[:, :-1][mask]
    logits = inner.lm_head(h).float()
    tok_loss = F.cross_entropy(logits, shift[mask], reduction="none")
    row = torch.arange(labels.shape[0], device=labels.device).unsqueeze(1).expand_as(shift)[mask]
    per_ex = torch.zeros(labels.shape[0], device=labels.device).index_add_(0, row, tok_loss)
    n = mask.sum(1).clamp(min=1)
    return (per_ex / n).mean()
