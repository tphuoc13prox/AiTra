"""Qwen2-VL-2B loading (4-bit NF4), LoRA attachment and the target-only loss.

Same recipe as Gate 1 (ADR-0001, Gate 1 amendments A2.1-A2.5), frozen in reader-ft-plan.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from aitra.hf_cache import cached

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
REVISION = "1860c46f12b7449d0f5b426a7474ab715342bc65"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GIB = 1024**3


def apply_memory_cap(cap_gib: float) -> dict[str, Any]:
    """Cap this process's CUDA caching allocator at ``cap_gib`` GiB (amendment 2026-12-10b).
    Call before the model loads. Returns what goes into provenance."""
    total = torch.cuda.get_device_properties(0).total_memory
    fraction = cap_gib * GIB / total
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    return {"cap_gib": cap_gib, "fraction": fraction, "total_memory_bytes": total}


def runtime_env() -> dict[str, Any]:
    """Environment settings recorded in provenance."""
    import os

    return {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "PYTORCH_CUDA_ALLOC_CONF")}


def load_processor(budget: int):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, min_pixels=256 * 28 * 28,
                                         max_pixels=budget * 28 * 28, **cached(MODEL_ID, REVISION))


def load_base(quantized: bool = True):
    from transformers import BitsAndBytesConfig, Qwen2VLForConditionalGeneration

    kwargs: dict[str, Any] = dict(revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa",
                                  low_cpu_mem_usage=True, device_map={"": 0})
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["lm_head"])
    return Qwen2VLForConditionalGeneration.from_pretrained(MODEL_ID, **kwargs, **cached(MODEL_ID, REVISION))


def lora_config(lora: dict[str, Any]):
    from peft import LoraConfig

    targets = "|".join(lora["targets"])
    return LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                      target_modules=rf".*language_model\..*\.({targets})", bias="none")


def prepare_for_training(model, lora: dict[str, Any]):
    """Freeze, upcast non-4-bit params (QLoRA), checkpoint the LLM, attach LoRA. Vision stays eval."""
    from peft import get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model = get_peft_model(model, lora_config(lora))
    peft_model.train()
    model.model.visual.eval()
    return peft_model


def load_for_inference(adapter: Path | None, quantized: bool = True):
    """Base model in eval mode, with the adapter merged in at runtime if given (not merged into weights)."""
    model = load_base(quantized)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.eval()
    return model


def base_of(model):
    """The underlying Qwen2VLForConditionalGeneration (unwraps PEFT)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def target_loss(model, ex: dict[str, Any], device: str = "cuda:0") -> torch.Tensor:
    """Mean CE over target tokens; the LM head is applied only at target-predicting positions."""
    inner = base_of(model)
    t = {k: v.to(device, non_blocking=True) for k, v in ex.items() if torch.is_tensor(v)}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = inner.model(input_ids=t["input_ids"], attention_mask=torch.ones_like(t["input_ids"]),
                          pixel_values=t["pixel_values"].to(torch.bfloat16), image_grid_thw=t["image_grid_thw"],
                          use_cache=False, return_dict=True)
        labels = t["labels"][0]
        tgt = (labels != -100).nonzero(as_tuple=True)[0]
        logits = inner.lm_head(out.last_hidden_state[0, tgt - 1])
    return F.cross_entropy(logits.float(), labels[tgt])
