"""Find a base model that is already on this machine, in any of the Hugging Face caches in use.

The reader's base (Qwen2-VL-2B) is in the default cache on C: and the parser's (Qwen3-1.7B) in
``D:/AiTraData/hf``, so no single ``HF_HOME`` finds both. Loaders pass ``**cached(model_id, revision)``
to ``from_pretrained``: it names the cache that has the model and forbids any download. A model that
is in neither raises ``BaseModelNotFound`` with every place that was searched.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from aitra.paths import DATA_ROOT


class BaseModelNotFound(FileNotFoundError):
    """The base model is not (completely) in any local cache. Nothing was downloaded."""


def cache_dirs() -> list[Path]:
    """Places to look, in order: what the environment names, the project's cache, the default cache."""
    env = os.environ
    dirs = [Path(env["HF_HUB_CACHE"])] if env.get("HF_HUB_CACHE") else []
    dirs += [Path(env["HF_HOME"]) / "hub"] if env.get("HF_HOME") else []
    dirs += [DATA_ROOT / "hf" / "hub", Path.home() / ".cache" / "huggingface" / "hub"]
    return list(dict.fromkeys(dirs))


def _missing_files(snapshot: Path) -> list[str]:
    """Files a causal/vision LM snapshot needs but does not have (an interrupted download)."""
    index = snapshot / "model.safetensors.index.json"
    if index.is_file():
        weights = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        weights = ["model.safetensors"]
    return [n for n in ("config.json", "tokenizer.json", *weights) if not (snapshot / n).is_file()]


def find_snapshot(model_id: str, revision: str) -> tuple[Path, Path]:
    """(cache folder, snapshot folder) of exactly this revision. Raises BaseModelNotFound."""
    looked = []
    for cache in cache_dirs():
        snapshot = cache / f"models--{model_id.replace('/', '--')}" / "snapshots" / revision
        if not snapshot.is_dir():
            looked.append(f"{cache} (not there)")
        elif missing := _missing_files(snapshot):
            looked.append(f"{cache} (incomplete: no {', '.join(missing)})")
        else:
            return cache, snapshot
    raise BaseModelNotFound(f"{model_id}@{revision[:8]} not found, nothing downloaded. Looked in: {'; '.join(looked)}")


def cached(model_id: str, revision: str) -> dict[str, Any]:
    """Keyword arguments for ``from_pretrained``. A model_id that is a local folder needs none."""
    if Path(model_id).is_dir():
        return {}
    return {"cache_dir": str(find_snapshot(model_id, revision)[0]), "local_files_only": True}
