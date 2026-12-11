"""Engines the app calls, loaded lazily, with one GPU model running at a time.

Design (docs/app-pipeline.md):

- An ``Engine`` is a named ``package.module:function``. Nothing is imported at startup; the module
  is imported on first use, so a model engine loads its weights on the first bill, not at boot.
- A model engine has a planned GPU size (``gib``). ``ModelManager.call`` holds one lock for all
  model engines (one GPU job at a time; requests queue) and, before a model engine runs for the
  first time, unloads the least recently used other model until the planned sizes fit the budget
  (6 GB card: reader ~3 GiB, parser ~1.5 GiB, budget 4.5 GiB = the per-process cap S1/S3 use).
  With a short budget the reader is unloaded before the parser loads, and the other way round.
- Unloading calls the module's ``unload()`` if it has one, else resets the module-level cache the
  engine keeps (``_READER`` for ``aitra.reader.infer``), then ``gc.collect()`` and
  ``torch.cuda.empty_cache()`` (only if torch is already imported and CUDA already initialised).
- If the module has ``load()``, it is called on first use so load time is reported apart from
  inference; otherwise the first call's time includes the load.

No model is loaded here in tests: engines are fakes.
"""

from __future__ import annotations

import gc
import importlib
import importlib.util
import logging
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

log = logging.getLogger("aitra.app")

DEFAULT_GPU_BUDGET_GIB = 4.5


@dataclass(frozen=True)
class ModelSpec:
    """Planned GPU memory of a model engine and the module attribute caching its model."""

    gib: float
    cache_attr: str | None = None


# Engines known to hold a GPU model. Sizes are planning numbers (coordinator, 2026-12-11);
# replace them with measured peaks on 17 Dec.
KNOWN_MODELS: dict[str, ModelSpec] = {
    "aitra.reader.infer:read_receipt": ModelSpec(gib=3.0, cache_attr="_READER"),  # Qwen2-VL-2B NF4 + LoRA
    "aitra.parser.infer:parse_split": ModelSpec(gib=1.5, cache_attr="_PARSER"),  # Qwen3-1.7B NF4 + LoRA
}


def split_spec(spec: str) -> tuple[str, str]:
    module, _, attr = spec.partition(":")
    if not module or not attr or ":" in attr:
        raise ValueError(f"expected 'package.module:function', got {spec!r}")
    return module, attr


class Engine:
    """A named callable, imported on first use. ``fn`` given directly means already loaded (tests)."""

    def __init__(self, name: str, spec: str | None = None, fn: Callable | None = None,
                 gib: float | None = None, cache_attr: str | None = None, check_import: bool = True):
        if (spec is None) == (fn is None):
            raise ValueError("give exactly one of spec or fn")
        known = KNOWN_MODELS.get(spec or "")
        self.name = name
        self.spec = spec
        self.gib = gib if gib is not None else (known.gib if known else 0.0)
        self.cache_attr = cache_attr if cache_attr is not None else (known.cache_attr if known else None)
        self._fn = fn
        self._module: ModuleType | None = None
        self.loads = 0
        self.last_load_ms: float | None = None
        if spec is not None:
            module, _ = split_spec(spec)
            if check_import and importlib.util.find_spec(module) is None:
                raise ValueError(f"engine {name!r}: module {module!r} not found")

    @property
    def is_model(self) -> bool:
        return self.gib > 0

    @property
    def loaded(self) -> bool:
        return self._fn is not None

    def load(self) -> float:
        """Import (and for model engines, load) on first use; returns milliseconds spent."""
        if self._fn is not None:
            return 0.0
        t0 = time.perf_counter()
        module, attr = split_spec(self.spec)  # type: ignore[arg-type]
        self._module = importlib.import_module(module)
        fn = getattr(self._module, attr)
        if self.is_model and callable(getattr(self._module, "load", None)):
            self._module.load()
        self._fn = fn
        self.loads += 1
        self.last_load_ms = round((time.perf_counter() - t0) * 1000, 1)
        return self.last_load_ms

    def unload(self) -> None:
        mod = self._module
        if mod is not None:
            if callable(getattr(mod, "unload", None)):
                mod.unload()
            elif self.cache_attr and hasattr(mod, self.cache_attr):
                setattr(mod, self.cache_attr, None)
        if self.spec is not None:  # a directly given fn (tests) stays callable
            self._fn = None
        self._module = None

    def __call__(self, *args: Any) -> Any:
        self.load()
        return self._fn(*args)  # type: ignore[misc]

    def status(self) -> dict[str, Any]:
        return {"name": self.name, "spec": self.spec, "gib": self.gib, "loaded": self.loaded,
                "loads": self.loads, "last_load_ms": self.last_load_ms}


def _cuda_free_gib() -> float | None:
    """Free GPU memory if this process already uses CUDA; never initialises CUDA itself."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return None
    free, _ = torch.cuda.mem_get_info()
    return free / 1024**3


def _release_gpu_cache() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


@dataclass
class CallTiming:
    load_ms: float = 0.0
    run_ms: float = 0.0
    unloaded: list[str] = field(default_factory=list)


class ModelManager:
    """Runs model engines one at a time and keeps the loaded ones within a GPU memory budget."""

    def __init__(self, budget_gib: float = DEFAULT_GPU_BUDGET_GIB,
                 free_gib: Callable[[], float | None] = _cuda_free_gib,
                 release: Callable[[], None] = _release_gpu_cache):
        self.budget_gib = budget_gib
        self._free_gib = free_gib
        self._release = release
        self._lock = threading.Lock()
        self._loaded: OrderedDict[str, Engine] = OrderedDict()  # least recently used first

    def call(self, engine: Engine, *args: Any) -> tuple[Any, CallTiming]:
        if not engine.is_model:  # CPU engine: first-use import time counts as run time, not model load
            timing = CallTiming()
            t0 = time.perf_counter()
            try:
                out = engine(*args)
            finally:
                timing.run_ms = round((time.perf_counter() - t0) * 1000, 1)
            return out, timing
        with self._lock:
            timing = CallTiming()
            if not engine.loaded:
                timing.unloaded = self._make_room(engine)
                timing.load_ms = engine.load()
            self._loaded[engine.name] = engine
            self._loaded.move_to_end(engine.name)
            t0 = time.perf_counter()
            try:
                out = engine(*args)
            finally:
                timing.run_ms = round((time.perf_counter() - t0) * 1000, 1)
            return out, timing

    def _planned_gib(self) -> float:
        return sum(e.gib for e in self._loaded.values() if e.loaded)

    def _short(self, engine: Engine) -> bool:
        if self._planned_gib() + engine.gib > self.budget_gib:
            return True
        free = self._free_gib()
        return free is not None and free < engine.gib

    def _make_room(self, engine: Engine) -> list[str]:
        unloaded = []
        while self._short(engine):
            victims = [n for n, e in self._loaded.items() if n != engine.name and e.loaded]
            if not victims:
                if engine.gib > self.budget_gib:
                    log.warning("engine %s (%.1f GiB) is larger than the GPU budget (%.1f GiB)",
                                engine.name, engine.gib, self.budget_gib)
                break
            self.unload(victims[0])
            unloaded.append(victims[0])
        return unloaded

    def unload(self, name: str) -> None:
        engine = self._loaded.pop(name, None)
        if engine is not None:
            log.info("unloading %s to free GPU memory", name)
            engine.unload()
            self._release()

    def unload_all(self) -> None:
        with self._lock:
            for name in list(self._loaded):
                self.unload(name)

    def status(self) -> dict[str, Any]:
        return {"budget_gib": self.budget_gib, "loaded": [n for n, e in self._loaded.items() if e.loaded],
                "planned_gib": self._planned_gib()}
