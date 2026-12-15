"""Local Qwen3-4B-Instruct-2507 (NF4) for the split data: seed lines, names, paraphrases, round-trip.

Pinned in docs/experiments/split-data-gen-plan.md (Amendments 2026-12-08 and 2026-12-09). Loads only
from the D: cache (``local_files_only``): nothing is downloaded here. GPU code is imported lazily,
so the rest of the package (and the tests, which use a fake model) runs on CPU.

Any object with the ``chat`` method below can stand in for the model (see tests).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
HF_CACHE = Path(r"D:\AiTraData\hf\hub")  # HF_HOME=D:\AiTraData\hf


class ChatModel(Protocol):
    def chat(self, convs: list[list[dict[str, str]]], *, max_new_tokens: int, sample: bool,
             seed: int | None = None) -> list[str]:
        """One reply per conversation. ``sample``: the frozen sampling settings, else greedy."""
        ...


class QwenChat:
    """transformers + bitsandbytes NF4, double quant, bf16 compute, SDPA, left padding."""

    temperature = 0.9
    top_p = 0.95  # top_k stays at the model's generation_config default (20)

    def __init__(self, batch_size: int = 16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device")
        self.torch = torch
        self.batch_size = batch_size
        t0 = time.time()
        kw = {"revision": REVISION, "cache_dir": str(HF_CACHE), "local_files_only": True}
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID, **kw)
        self.tok.padding_side = "left"
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, quantization_config=bnb, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": 0}, **kw)
        self.model.eval()
        self.load_seconds = time.time() - t0
        self.gen_seconds = 0.0
        self.new_tokens = 0
        self.top_k = self.model.generation_config.top_k

    def _prompts(self, convs: list[list[dict[str, str]]]) -> list[str]:
        return [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]

    def chat(self, convs, *, max_new_tokens, sample, seed=None):
        torch = self.torch
        out: list[str] = []
        for b in range(0, len(convs), self.batch_size):
            enc = self.tok(self._prompts(convs[b:b + self.batch_size]), return_tensors="pt", padding=True).to(0)
            if seed is not None:
                torch.manual_seed(seed)
            kw = {"do_sample": True, "temperature": self.temperature, "top_p": self.top_p} if sample else \
                {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
            t0 = time.time()
            with torch.inference_mode():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id, **kw)
            self.gen_seconds += time.time() - t0
            new = gen[:, enc["input_ids"].shape[1]:]
            self.new_tokens += int((new != self.tok.pad_token_id).sum())
            out += self.tok.batch_decode(new, skip_special_tokens=True)
        return out

    def release(self) -> None:
        """Free the GPU memory (weights and cache); stats() keeps working afterwards."""
        import gc
        self.model = None
        gc.collect()
        self.torch.cuda.empty_cache()

    def stats(self) -> dict:
        torch = self.torch
        return {
            "model": MODEL_ID,
            "revision": REVISION,
            "load_seconds": round(self.load_seconds, 1),
            "gen_seconds": round(self.gen_seconds, 1),
            "new_tokens": self.new_tokens,
            "tokens_per_s": round(self.new_tokens / self.gen_seconds, 1) if self.gen_seconds else None,
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "sampling": {"temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k},
            "batch_size": self.batch_size,
        }
