"""Gate 1: can a QLoRA fine-tune of a receipt-reader VLM train on the RTX 4050 (6 GB)?

Spec: docs/experiments/gate1-vlm-qlora-fit-plan.md (read it before changing anything here).
This measures feasibility only (memory, speed, gradients flowing), never accuracy.

Run from the worktree root:

    PYTHONPATH=src python experiments/gate1_vlm_qlora_fit/run.py --model vintern --config primary
    PYTHONPATH=src python experiments/gate1_vlm_qlora_fit/run.py --model vintern --config primary --resume-check

Official runs use --steps 50 (the default) and write results/gate1-vlm-qlora-fit/<model>-<config>.json.
Any other --steps is a smoke test: its JSON goes to D:/AiTraData/scratch/gate1-vlm-qlora-fit/ and is
never a result.

Implementation notes (all recorded in the result JSON under config.implementation):
- The loss is the mean token cross-entropy over the target (JSON) tokens only, exactly as with -100
  labels, but the LM head is applied only at the positions that predict a target token. This avoids
  materialising full-vocabulary logits (152k) for the ~1,000-1,300 image and prompt positions that
  carry no loss. It changes memory, not the loss.
- Vision encoder and projector are frozen and run under torch.no_grad() in eval mode.
- Vintern's remote code forces eager attention in the LLM when flash-attn is missing; this script
  switches the LLM to SDPA after loading (the plan allows "eager/SDPA").
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from aitra.paths import CHECKPOINTS_DIR, DATA_ROOT, RESULTS_DIR
from aitra.provenance import provenance

EXPERIMENT = "gate1-vlm-qlora-fit"
SEED = 1207
OFFICIAL_STEPS = 50
N_EXAMPLES = 8
IMAGE_SIZE = (1080, 2400)  # width, height: phone-photo receipt shape
GIB = 1024**3

MODELS: dict[str, dict[str, Any]] = {
    "vintern": {
        "id": "5CD-AI/Vintern-1B-v3_5",
        # Pinned at download on 2026-12-07; see the plan's Amendments.
        "revision": "21c17f9e35d829484ee4520338462b6fcde178e5",
    },
    "qwen2vl": {
        "id": "Qwen/Qwen2-VL-2B-Instruct",
        "revision": "1860c46f12b7449d0f5b426a7474ab715342bc65",
    },
}

LORA_ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]

# Placeholder instruction; content does not matter for this feasibility test.
PROMPT = "Extract the receipt as JSON."

P2_LIMIT_GIB = 4.50
P3_LIMIT_S = 5.0
P4_LIMIT_RATIO = 0.50


# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------


def build_config(model: str, config: str, steps: int) -> dict[str, Any]:
    """Frozen settings from the plan. Retries are cumulative: retry2 includes retry1, retry3 both."""
    if config in ("secondary", "stress") and model != "vintern":
        raise SystemExit(f"--config {config} exists only for --model vintern (see the plan)")

    level = {"primary": 0, "secondary": 0, "stress": 0, "retry1": 1, "retry2": 2, "retry3": 3}[config]
    cfg: dict[str, Any] = {
        "experiment": EXPERIMENT,
        "model": model,
        "model_id": MODELS[model]["id"],
        "revision": MODELS[model]["revision"],
        "config": config,
        "steps": steps,
        "official": steps == OFFICIAL_STEPS,
        "seed": SEED,
        "n_examples": N_EXAMPLES,
        "image_size_wh": list(IMAGE_SIZE),
        "target_tokens": 512 if level >= 2 else 768,
        "quantization": "none-bf16" if config == "secondary" else "nf4-4bit-double-quant",
        "compute_dtype": "bfloat16",
        "lora": {
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "targets": LORA_ATTN if level >= 3 else LORA_ALL,
            "scope": "language model only",
        },
        "gradient_checkpointing": True,
        "prepare_model_for_kbit_training": config != "secondary",
        "optimizer": {"name": "bnb.PagedAdamW8bit", "lr": 2e-4, "weight_decay": 0.0, "warmup": 0},
        "scheduler": "constant",
        "batch_size": 1,
        "grad_accum": 1,
        "implementation": {
            "loss": "mean CE over target tokens; LM head applied only at target-predicting positions",
            "vision": "frozen, eval mode, torch.no_grad()",
            "autocast": "torch.autocast(cuda, bfloat16)",
            "bnb_skip_modules": ["lm_head"],
            "retries_cumulative": True,
        },
    }
    if model == "vintern":
        cfg["image"] = {"tile": 448, "max_num": 4 if level >= 1 else 6, "thumbnail": True, "min_num": 1}
        if config == "stress":
            # Amendment 2026-12-08 (A3 option a): informational, forces 2 wide x 3 high + thumbnail = 7 tiles.
            cfg["image"]["force_grid_wh"] = [2, 3]
        cfg["max_seq_len"] = 2816 - (256 if level >= 2 else 0)
        cfg["attention"] = {"vision": "eager (naive, remote code)", "llm": "sdpa (overridden after load)"}
    else:
        cfg["image"] = {"min_pixels": 256 * 28 * 28, "max_pixels": (768 if level >= 1 else 1280) * 28 * 28}
        cfg["max_seq_len"] = 2304 - (256 if level >= 2 else 0)
        cfg["attention"] = {"vision": "sdpa", "llm": "sdpa"}
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------------
# Placeholder data (seed 1207): 8 images + 8 receipt-shaped JSON targets, no real content
# --------------------------------------------------------------------------------------------


def make_placeholder_receipt(rng: random.Random, n_items: int) -> dict[str, Any]:
    items = []
    for _ in range(n_items):
        qty = rng.randint(1, 4)
        unit = rng.randint(1, 60) * 5000
        items.append(
            {
                "name": f"ITEM-{rng.randint(0, 9999):04d} {rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(10, 99)}",
                "quantity": qty,
                "unit_price": unit,
                "amount": qty * unit,
            }
        )
    subtotal = sum(i["amount"] for i in items)
    discount = rng.choice([0, 0, 10000, 20000])
    service = round(subtotal * 0.05)
    vat = round((subtotal - discount + service) * 0.08)
    return {
        "schema_version": "0.1",
        "merchant": f"MERCHANT-{rng.randint(0, 999):03d}",
        "items": items,
        "subtotal": subtotal,
        "discount": discount,
        "service_fee": service,
        "vat": vat,
        "vat_included": False,
        "total": subtotal - discount + service + vat,
    }


def make_target_ids(tokenizer, rng: random.Random, target_tokens: int, eos_id: int) -> list[int]:
    """A receipt-shaped JSON string tokenized to exactly `target_tokens` ids (last one is eos)."""
    n_items = 8
    while True:
        text = json.dumps(make_placeholder_receipt(rng, n_items), ensure_ascii=False)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) >= target_tokens - 1:
            return ids[: target_tokens - 1] + [eos_id]
        n_items += 8


def make_image(rng: random.Random) -> Image.Image:
    w, h = IMAGE_SIZE
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=30)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    y = 60
    while y < h - 60:
        left = f"ITEM-{rng.randint(0, 9999):04d} x{rng.randint(1, 4)}"
        right = f"{rng.randint(1, 300) * 1000:,}"
        draw.text((50, y), left, fill="black", font=font)
        draw.text((w - 50 - 12 * len(right) * 2, y), right, fill="black", font=font)
        y += rng.choice([40, 44, 48])
    return img


# --------------------------------------------------------------------------------------------
# Vintern (InternVL2.5-style) image preprocessing: dynamic 448-px tiling + thumbnail
# --------------------------------------------------------------------------------------------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _closest_aspect_ratio(aspect, ratios, width, height, tile):
    best_diff, best = float("inf"), (1, 1)
    area = width * height
    for r in ratios:
        target = r[0] / r[1]
        diff = abs(aspect - target)
        if diff < best_diff:
            best_diff, best = diff, r
        elif diff == best_diff and area > 0.5 * tile * tile * r[0] * r[1]:
            best = r
    return best


def vintern_tiles(image: Image.Image, tile: int, min_num: int, max_num: int, thumbnail: bool,
                  force_grid_wh: list[int] | None = None):
    w, h = image.size
    if force_grid_wh is not None:
        gw, gh = force_grid_wh
    else:
        ratios = sorted(
            {(i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
             if min_num <= i * j <= max_num},
            key=lambda x: x[0] * x[1],
        )
        gw, gh = _closest_aspect_ratio(w / h, ratios, w, h, tile)
    resized = image.resize((tile * gw, tile * gh))
    tiles = []
    for idx in range(gw * gh):
        col, row = idx % gw, idx // gw
        tiles.append(resized.crop((col * tile, row * tile, (col + 1) * tile, (row + 1) * tile)))
    if thumbnail and len(tiles) != 1:
        tiles.append(image.resize((tile, tile)))
    return tiles, (gw, gh)


def vintern_pixel_values(image: Image.Image, img_cfg: dict[str, Any]) -> tuple[torch.Tensor, list[int]]:
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode

    tf = T.Compose([
        T.Resize((img_cfg["tile"], img_cfg["tile"]), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tiles, grid = vintern_tiles(image, img_cfg["tile"], img_cfg["min_num"], img_cfg["max_num"], img_cfg["thumbnail"],
                                img_cfg.get("force_grid_wh"))
    return torch.stack([tf(t) for t in tiles]), list(grid)


# --------------------------------------------------------------------------------------------
# Model loading and per-example inputs
# --------------------------------------------------------------------------------------------


def bnb_config(cfg):
    from transformers import BitsAndBytesConfig

    if cfg["quantization"] == "none-bf16":
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=cfg["implementation"]["bnb_skip_modules"],
    )


class Runner:
    """Holds the model, its inputs and the model-specific forward that returns the target loss."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.device = torch.device("cuda:0")
        if cfg["model"] == "vintern":
            self._load_vintern()
        else:
            self._load_qwen2vl()

    # ---- Vintern ----------------------------------------------------------------------------
    def _load_vintern(self):
        from transformers import AutoModel, AutoTokenizer

        cfg = self.cfg
        mid, rev = cfg["model_id"], cfg["revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(mid, revision=rev, trust_remote_code=True, use_fast=False)
        kwargs = dict(
            revision=rev,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            use_flash_attn=False,
            device_map={"": 0},
        )
        q = bnb_config(cfg)
        if q is not None:
            kwargs["quantization_config"] = q
        model = AutoModel.from_pretrained(mid, **kwargs)
        # Remote code sets eager when flash-attn is missing; Qwen2 in transformers 4.57 reads this per call.
        model.language_model.config._attn_implementation = "sdpa"
        self.inner = model
        self.llm = model.language_model  # Qwen2ForCausalLM
        self.lm_head = model.language_model.lm_head
        self.frozen_modules = [model.vision_model, model.mlp1]
        self.img_context_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        model.img_context_token_id = self.img_context_id
        self.eos_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        conv_mod = sys.modules[type(model).__module__]
        self._conv = conv_mod.get_conv_template(model.template)
        self._conv.system_message = model.system_message

    def _vintern_example(self, image, target_ids):
        pv, grid = vintern_pixel_values(image, self.cfg["image"])
        n_img_tokens = self.inner.num_image_token * pv.shape[0]
        conv = copy.deepcopy(self._conv)
        conv.append_message(conv.roles[0], "<image>\n" + PROMPT)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt().replace("<image>", "<img>" + "<IMG_CONTEXT>" * n_img_tokens + "</img>", 1)
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        ids = prompt_ids + target_ids
        return {
            "input_ids": torch.tensor([ids]),
            "labels": torch.tensor([[-100] * len(prompt_ids) + target_ids]),
            "pixel_values": pv.to(torch.bfloat16),
            "stats": {"image_tokens": n_img_tokens, "tiles": int(pv.shape[0]), "tile_grid_wh": grid,
                      "prompt_tokens": len(prompt_ids), "target_tokens": len(target_ids), "total_tokens": len(ids)},
        }

    def _vintern_hidden(self, ex):
        input_ids = ex["input_ids"]
        embeds = self.llm.get_input_embeddings()(input_ids)
        with torch.no_grad():
            vit = self.inner.extract_feature(ex["pixel_values"])  # (tiles, 256, C)
        vit = vit.reshape(-1, vit.shape[-1]).to(embeds.dtype)
        mask = (input_ids == self.img_context_id).unsqueeze(-1).expand_as(embeds)
        embeds = embeds.masked_scatter(mask, vit)
        out = self.llm.model(inputs_embeds=embeds, attention_mask=torch.ones_like(input_ids), use_cache=False)
        return out.last_hidden_state

    # ---- Qwen2-VL ---------------------------------------------------------------------------
    def _load_qwen2vl(self):
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        cfg = self.cfg
        mid, rev = cfg["model_id"], cfg["revision"]
        self.processor = AutoProcessor.from_pretrained(
            mid, revision=rev, min_pixels=cfg["image"]["min_pixels"], max_pixels=cfg["image"]["max_pixels"]
        )
        self.tokenizer = self.processor.tokenizer
        kwargs = dict(revision=rev, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                      low_cpu_mem_usage=True, device_map={"": 0})
        q = bnb_config(cfg)
        if q is not None:
            kwargs["quantization_config"] = q
        model = Qwen2VLForConditionalGeneration.from_pretrained(mid, **kwargs)
        self.inner = model
        self.llm = model.model.language_model  # Qwen2VLTextModel
        self.lm_head = model.lm_head
        self.frozen_modules = [model.model.visual]
        self.eos_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")

    def _qwen2vl_example(self, image, target_ids):
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "user", "content": [
            {"type": "image", "image": image,
             "min_pixels": self.cfg["image"]["min_pixels"], "max_pixels": self.cfg["image"]["max_pixels"]},
            {"type": "text", "text": PROMPT},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages)
        enc = self.processor(text=[text], images=image_inputs, return_tensors="pt")
        prompt_ids = enc["input_ids"][0].tolist()
        ids = prompt_ids + target_ids
        grid = enc["image_grid_thw"]
        n_img_tokens = int(grid.prod(-1).sum().item() // 4)  # 2x2 patch merge
        return {
            "input_ids": torch.tensor([ids]),
            "labels": torch.tensor([[-100] * len(prompt_ids) + target_ids]),
            "pixel_values": enc["pixel_values"].to(torch.bfloat16),
            "image_grid_thw": grid,
            "stats": {"image_tokens": n_img_tokens, "resized_hw": [int(grid[0, 1]) * 14, int(grid[0, 2]) * 14],
                      "prompt_tokens": len(prompt_ids), "target_tokens": len(target_ids), "total_tokens": len(ids)},
        }

    def _qwen2vl_hidden(self, ex):
        out = self.inner.model(
            input_ids=ex["input_ids"],
            attention_mask=torch.ones_like(ex["input_ids"]),
            pixel_values=ex["pixel_values"],
            image_grid_thw=ex["image_grid_thw"],
            use_cache=False,
            return_dict=True,
        )
        return out.last_hidden_state

    # ---- common -----------------------------------------------------------------------------
    def build_examples(self) -> list[dict[str, Any]]:
        rng = random.Random(SEED)
        examples = []
        for _ in range(N_EXAMPLES):
            image = make_image(rng)
            target = make_target_ids(self.tokenizer, rng, self.cfg["target_tokens"], self.eos_id)
            if self.cfg["model"] == "vintern":
                ex = self._vintern_example(image, target)
            else:
                ex = self._qwen2vl_example(image, target)
            ex["stats"]["fits_max_seq_len"] = ex["stats"]["total_tokens"] <= self.cfg["max_seq_len"]
            if not ex["stats"]["fits_max_seq_len"]:
                raise SystemExit(f"example has {ex['stats']['total_tokens']} tokens > max_seq_len "
                                 f"{self.cfg['max_seq_len']}; the plan's budget is wrong, write an amendment")
            examples.append(ex)
        return examples

    def loss(self, ex_cpu: dict[str, Any]) -> torch.Tensor:
        ex = {k: (v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in ex_cpu.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self._vintern_hidden(ex) if self.cfg["model"] == "vintern" else self._qwen2vl_hidden(ex)
            labels = ex["labels"][0]
            tgt = (labels != -100).nonzero(as_tuple=True)[0]
            h = hidden[0, tgt - 1]  # position t-1 predicts token t
            logits = self.lm_head(h)
        return F.cross_entropy(logits.float(), labels[tgt])


def add_lora(runner: Runner) -> Any:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    cfg = runner.cfg
    model = runner.inner
    if cfg["prepare_model_for_kbit_training"]:
        # Gradient checkpointing is enabled on the LLM below: InternVLChatModel does not declare
        # supports_gradient_checkpointing, so the same path is used for both models.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        for p in model.parameters():
            p.requires_grad = False
    runner.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = "|".join(cfg["lora"]["targets"])
    lcfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=rf".*language_model\..*\.({targets})",
        bias="none",
    )
    peft_model = get_peft_model(model, lcfg)
    peft_model.train()
    for m in runner.frozen_modules:
        m.eval()
    return peft_model


def module_report(model) -> dict[str, Any]:
    import bitsandbytes as bnb

    lin4 = sum(1 for m in model.modules() if isinstance(m, bnb.nn.Linear4bit))
    plain = sorted({n for n, m in model.named_modules()
                    if type(m) is torch.nn.Linear and "lora_" not in n})
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    dtypes: dict[str, int] = {}
    for p in model.parameters():
        dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
    return {"linear4bit_modules": lin4, "unquantized_linear_modules": plain[:50],
            "n_unquantized_linear_modules": len(plain), "trainable_params": trainable,
            "total_params_stored": total, "params_by_dtype": dtypes}


# --------------------------------------------------------------------------------------------
# Training loop and checkpoints
# --------------------------------------------------------------------------------------------


def make_optimizer(peft_model, cfg):
    import bitsandbytes as bnb
    from transformers import get_constant_schedule

    params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = bnb.optim.PagedAdamW8bit(params, lr=cfg["optimizer"]["lr"], weight_decay=cfg["optimizer"]["weight_decay"])
    return opt, get_constant_schedule(opt), params


def rng_state() -> dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def set_rng_state(s: dict[str, Any]) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def save_checkpoint(path: Path, peft_model, opt, sched, step: int) -> dict[str, Any]:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    path.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(path))
    torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "rng": rng_state(),
                "step": step, "data_position": step % N_EXAMPLES}, path / "trainer_state.pt")
    seconds = time.perf_counter() - t0
    return {"path": str(path), "step": step, "save_seconds": seconds, "size_bytes": dir_size(path)}


def load_checkpoint(path: Path, peft_model, opt, sched) -> dict[str, Any]:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    set_peft_model_state_dict(peft_model, load_file(str(path / "adapter_model.safetensors"), device="cuda:0"))
    state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    set_rng_state(state["rng"])
    torch.cuda.synchronize()
    return {"step": state["step"], "data_position": state["data_position"],
            "load_seconds": time.perf_counter() - t0}


def train(runner: Runner, peft_model, examples, first_step: int, last_step: int, opt, sched, params, log):
    """Steps are 1-based; step s uses example (s-1) % 8. Stops at the first OOM."""
    for step in range(first_step, last_step + 1):
        ex = examples[(step - 1) % N_EXAMPLES]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            loss = runner.loss(ex)
            loss.backward()
            grad_norm = torch.norm(torch.stack([p.grad.detach().float().norm() for p in params if p.grad is not None]))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        except torch.OutOfMemoryError as e:
            log["oom"] = True
            log["oom_step"] = step
            log["oom_message"] = str(e).splitlines()[0][:300]
            opt.zero_grad(set_to_none=True)
            return
        dt = time.perf_counter() - t0
        log["steps"].append({
            "step": step,
            "example": (step - 1) % N_EXAMPLES,
            "loss": float(loss.item()),
            "grad_norm": float(grad_norm.item()),
            "seconds": dt,
            "max_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
            "max_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
        })
        print(f"step {step:3d}  loss {loss.item():.4f}  {dt:6.2f}s  "
              f"reserved {torch.cuda.max_memory_reserved() / GIB:.2f} GiB", flush=True)


# --------------------------------------------------------------------------------------------
# Measurement helpers
# --------------------------------------------------------------------------------------------


def nvidia_smi() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.free,memory.total",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def gpu_processes() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def extra_versions() -> dict[str, str]:
    out = {}
    for name in ("torchvision", "qwen-vl-utils", "timm", "einops", "pillow", "numpy", "huggingface_hub",
                 "tokenizers", "safetensors"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    out["cuda_runtime"] = torch.version.cuda
    return out


def criteria(log: dict[str, Any], steps: int) -> dict[str, Any]:
    s = log["steps"]
    losses = [x["loss"] for x in s]
    times = {x["step"]: x["seconds"] for x in s}
    official = steps == OFFICIAL_STEPS
    p1 = (not log["oom"]) and len(s) == steps
    peak = log["memory"]["peak_reserved_gib_process"]
    p2 = peak is not None and peak <= P2_LIMIT_GIB
    window = [times[k] for k in range(11, steps + 1) if k in times]
    median = statistics.median(window) if window else None
    ratio = None
    if len(losses) >= 10:
        ratio = statistics.mean(losses[-5:]) / statistics.mean(losses[:5])
    out = {
        "P1_no_oom_all_steps": p1,
        "P2_peak_reserved_gib": peak,
        "P2_pass": p2,
        "P3_median_step_s_11_to_end": median,
        "P3_pass": (median is not None and median <= P3_LIMIT_S) if p1 else False,
        "P4_loss_ratio_last5_over_first5": ratio,
        "P4_pass": (ratio is not None and ratio <= P4_LIMIT_RATIO) if p1 else False,
        "note": None if official else f"smoke test with {steps} steps: NOT a Gate 1 result",
    }
    out["candidate_passes"] = bool(official and p1 and p2 and out["P3_pass"] and out["P4_pass"])
    return out


def output_dir(steps: int) -> Path:
    if steps == OFFICIAL_STEPS:
        return RESULTS_DIR / EXPERIMENT
    return DATA_ROOT / "scratch" / EXPERIMENT


def run_name(model: str, config: str, steps: int) -> str:
    return f"{model}-{config}" + ("" if steps == OFFICIAL_STEPS else f"-steps{steps}")


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"wrote {path}", flush=True)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------------
# Phases
# --------------------------------------------------------------------------------------------


def setup(cfg: dict[str, Any], log: dict[str, Any]):
    """Load model, add LoRA, build examples. Records setup memory and time."""
    set_seed(SEED)
    free, total = torch.cuda.mem_get_info()
    log["vram_before"] = {"torch_free_gib": free / GIB, "torch_total_gib": total / GIB,
                          "nvidia_smi": nvidia_smi(), "gpu_processes": gpu_processes()}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    runner = Runner(cfg)
    peft_model = add_lora(runner)
    examples = runner.build_examples()
    log["setup_seconds"] = time.perf_counter() - t0
    log["modules"] = module_report(peft_model)
    log["examples"] = [ex["stats"] for ex in examples]
    log["memory"]["after_setup_allocated_gib"] = torch.cuda.memory_allocated() / GIB
    log["memory"]["setup_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
    opt, sched, params = make_optimizer(peft_model, cfg)
    return runner, peft_model, examples, opt, sched, params


def finish_memory(log):
    log["memory"]["peak_allocated_gib_process"] = torch.cuda.max_memory_allocated() / GIB
    log["memory"]["peak_reserved_gib_process"] = torch.cuda.max_memory_reserved() / GIB


def phase_full(cfg, args) -> dict[str, Any]:
    log: dict[str, Any] = {"start_utc": now(), "oom": False, "oom_step": None, "steps": [], "memory": {}}
    try:
        runner, peft_model, examples, opt, sched, params = setup(cfg, log)
        train(runner, peft_model, examples, 1, cfg["steps"], opt, sched, params, log)
    except torch.OutOfMemoryError as e:  # OOM while loading or building inputs
        log["oom"] = True
        log["oom_step"] = 0
        log["oom_message"] = str(e).splitlines()[0][:300]
    finish_memory(log)
    log["end_utc"] = now()
    return log


def phase_first(cfg, args) -> None:
    """Resume check, part 1: train to the checkpoint step, save, then wait to be killed."""
    log: dict[str, Any] = {"start_utc": now(), "oom": False, "oom_step": None, "steps": [], "memory": {}}
    runner, peft_model, examples, opt, sched, params = setup(cfg, log)
    k = cfg["steps"] // 2
    train(runner, peft_model, examples, 1, k, opt, sched, params, log)
    if log["oom"]:
        raise SystemExit("OOM before checkpoint; resume check impossible")
    log["checkpoint"] = save_checkpoint(Path(args.ckpt_dir), peft_model, opt, sched, k)
    finish_memory(log)
    write_json(Path(args.ckpt_dir) / "first_half.json", log)
    print("CHECKPOINT_SAVED", flush=True)
    while True:  # the parent kills this process (simulates Ctrl+C / end of session)
        time.sleep(60)


def phase_resume(cfg, args) -> None:
    t_proc = time.perf_counter()
    log: dict[str, Any] = {"start_utc": now(), "oom": False, "oom_step": None, "steps": [], "memory": {}}
    runner, peft_model, examples, opt, sched, params = setup(cfg, log)
    info = load_checkpoint(Path(args.ckpt_dir), peft_model, opt, sched)
    info["process_start_to_ready_seconds"] = time.perf_counter() - t_proc
    log["resume"] = info
    train(runner, peft_model, examples, info["step"] + 1, cfg["steps"], opt, sched, params, log)
    finish_memory(log)
    log["end_utc"] = now()
    write_json(Path(args.ckpt_dir) / "second_half.json", log)


def child(args, phase: str, ckpt: Path | None = None, capture: bool = False):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--model", args.model, "--config", args.config,
           "--steps", str(args.steps), "--phase", phase]
    if ckpt is not None:
        cmd += ["--ckpt-dir", str(ckpt)]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if capture:
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                encoding="utf-8", errors="replace")
    return subprocess.run(cmd, env=env)


def resume_check(cfg, args) -> None:
    import shutil

    name = run_name(args.model, args.config, args.steps)
    out = output_dir(args.steps)
    ref_path = out / f"{name}.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else None
    if ref is None or ref["provenance"]["config_hash"] != provenance(cfg, SEED)["config_hash"]:
        print(f"no uninterrupted reference at {ref_path}; running it first", flush=True)
        if child(args, "full").returncode != 0:
            raise SystemExit("uninterrupted reference run failed")
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
    if ref["log"]["oom"]:
        raise SystemExit("reference run hit OOM (fails P1): no resume check, per the plan")

    ckpt = CHECKPOINTS_DIR / "gate1" / name / f"step-{args.steps // 2}"
    if ckpt.exists():
        shutil.rmtree(ckpt)
    proc = child(args, "first", ckpt, capture=True)
    saved = False
    for line in proc.stdout:
        print("[first] " + line, end="", flush=True)
        if "CHECKPOINT_SAVED" in line:
            saved = True
            break
    proc.kill()  # hard kill, no clean shutdown
    proc.wait()
    if not saved:
        raise SystemExit("first half ended without saving a checkpoint")
    if child(args, "resume", ckpt).returncode != 0:
        raise SystemExit("resume phase failed")

    first = json.loads((ckpt / "first_half.json").read_text(encoding="utf-8"))
    second = json.loads((ckpt / "second_half.json").read_text(encoding="utf-8"))
    ref_loss = {s["step"]: s["loss"] for s in ref["log"]["steps"]}
    diffs = {s["step"]: abs(s["loss"] - ref_loss[s["step"]]) for s in second["steps"] if s["step"] in ref_loss}
    result = {
        "experiment": EXPERIMENT,
        "run": f"{name}-resume",
        "provenance": provenance(cfg, SEED),
        "reference_result": str(ref_path),
        "reference_commit": ref["provenance"]["commit"],
        "checkpoint": first["checkpoint"],
        "resume": second["resume"],
        "first_half_steps": first["steps"],
        "second_half_steps": second["steps"],
        "second_half_oom": second["oom"],
        "max_abs_loss_diff_vs_uninterrupted": max(diffs.values()) if diffs else None,
        "abs_loss_diff_by_step": diffs,
        "peak_reserved_gib_first": first["memory"]["peak_reserved_gib_process"],
        "peak_reserved_gib_resume": second["memory"]["peak_reserved_gib_process"],
        "note": None if cfg["official"] else f"smoke test with {args.steps} steps: NOT a Gate 1 result",
    }
    write_json(out / f"{name}-resume.json", result)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--config", choices=["primary", "retry1", "retry2", "retry3", "secondary", "stress"], default="primary")
    ap.add_argument("--steps", type=int, default=OFFICIAL_STEPS)
    ap.add_argument("--resume-check", action="store_true")
    ap.add_argument("--phase", choices=["full", "first", "resume"], default="full", help=argparse.SUPPRESS)
    ap.add_argument("--ckpt-dir", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.steps < 2:
        raise SystemExit("--steps must be >= 2")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")

    cfg = build_config(args.model, args.config, args.steps)
    if args.resume_check:
        resume_check(cfg, args)
    elif args.phase == "first":
        phase_first(cfg, args)
    elif args.phase == "resume":
        phase_resume(cfg, args)
    else:
        log = phase_full(cfg, args)
        result = {
            "experiment": EXPERIMENT,
            "run": run_name(args.model, args.config, args.steps),
            "provenance": provenance(cfg, SEED),
            "extra_versions": extra_versions(),
            "criteria": criteria(log, args.steps),
            "log": log,
        }
        write_json(output_dir(args.steps) / f"{result['run']}.json", result)


if __name__ == "__main__":
    main()
