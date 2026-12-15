"""Engines the app calls, loaded lazily, with one GPU model running at a time.

Design (docs/app-pipeline.md):

- An ``Engine`` is a named ``package.module:function``. Nothing is imported at startup; the module
  is imported on first use, so a model engine loads its weights on the first bill, not at boot.
- A model engine has a planned GPU size (``gib``). ``ModelManager.call`` holds one lock for all
  model engines (one GPU job at a time; requests queue) and, before a model engine runs for the
  first time, unloads the least recently used other model until the planned sizes fit the budget
  (6 GB card: reader 2.4 GiB, parser 2.0 GiB, budget 4.5 GiB = the per-process cap S1/S3 use).
  With a short budget the reader is unloaded before the parser loads, and the other way round.
- Unloading calls the module's ``unload()`` if it has one, else resets the module-level cache the
  engine keeps (``_READER`` for ``aitra.reader.infer``), then ``gc.collect()`` and
  ``torch.cuda.empty_cache()`` (only if torch is already imported and CUDA already initialised).
- A model engine that runs out of GPU memory is tried once more after the other models are unloaded.
- Loading is apart from running: the module's ``load()`` if it has one, else ``ModelSpec.load``. A failed
  load raises ``ModelLoadError``; the next request tries again.
- ``ModelManager.start_loading`` loads the configured models in a background thread when the app
  starts. Requests wait for that load (same lock); if it fails, the waiting ones do not repeat it.

No model is loaded here in tests: engines are fakes.
"""

from __future__ import annotations

import gc
import importlib
import importlib.util
import json
import logging
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

log = logging.getLogger("aitra.app")

DEFAULT_GPU_BUDGET_GIB = 4.5


@dataclass(frozen=True)
class ModelSpec:
    """Planned GPU memory of a model engine, the module attribute caching its model, and the package
    config naming its base model (``model_id``, ``revision``)."""

    gib: float
    cache_attr: str | None = None
    config: str | None = None
    load: Callable[[ModuleType], None] | None = None  # for a module without a load() hook


def _load_reader(module: ModuleType) -> None:
    """What ``read_receipt`` does on its first call, so the weights can load before the first photo.
    Like S3's parser, refuse to start next to another python job on the GPU (a training run)."""
    if module._READER is None:
        from aitra.parser.model import other_gpu_python

        adapter = module.app_adapter()  # a wrong path fails before any weight is loaded
        if others := other_gpu_python():
            raise RuntimeError(f"GPU BUSY: another python compute process is running: {others}")
        module._READER = module.Reader(adapter)


# Engines known to hold a GPU model. Sizes: peaks measured 2026-12-14 (results/app-e2e), reserved
# memory, rounded up: reader 2.1 (1.5 at rest), parser 1.9 while loading (1.4 at rest).
KNOWN_MODELS: dict[str, ModelSpec] = {
    "aitra.reader.infer:read_receipt": ModelSpec(gib=2.4, cache_attr="_READER", config="reader/config.json",
                                                    load=_load_reader),  # Qwen2-VL-2B NF4 + LoRA
    "aitra.parser.infer:parse_split": ModelSpec(gib=2.0, cache_attr="_PARSER", config="parser/ft_config.json"),  # Qwen3-1.7B NF4 + LoRA
}


def split_spec(spec: str) -> tuple[str, str]:
    module, _, attr = spec.partition(":")
    if not module or not attr or ":" in attr:
        raise ValueError(f"expected 'package.module:function', got {spec!r}")
    return module, attr


class ModelLoadError(RuntimeError):
    """A model engine could not be loaded. ``oom``: for lack of GPU memory."""

    def __init__(self, message: str, oom: bool = False):
        super().__init__(message)
        self.oom = oom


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
        self.base: dict[str, str] | None = None  # {"model_id", "revision"} of a known model engine
        if known and known.config:
            cfg = json.loads((Path(__file__).parents[1] / known.config).read_text(encoding="utf-8"))
            self.base = {k: cfg[k] for k in ("model_id", "revision")}
        self._load_hook = known.load if known else None
        self._fn = fn
        self._module: ModuleType | None = None
        self.loading = False  # being loaded, or next in line at startup
        self.failed_loads = 0
        self.load_error: ModelLoadError | None = None  # of the last load, None once one succeeds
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
        if not self.is_model:
            return self._load()
        self.loading, error = True, None
        try:
            return self._load()
        except (Exception, SystemExit) as e:  # noqa: BLE001 - SystemExit must not stop the server
            error = ModelLoadError(f"{type(e).__name__}: {e}", oom=is_gpu_oom(e))
        finally:
            self.loading = False
        # Raised here, not in the except block: the original traceback would keep half-loaded weights alive.
        self.failed_loads += 1
        self.load_error = error
        raise error

    def _load(self) -> float:
        t0 = time.perf_counter()
        module, attr = split_spec(self.spec)  # type: ignore[arg-type]
        self._module = importlib.import_module(module)
        fn = getattr(self._module, attr)
        if self.is_model and callable(getattr(self._module, "load", None)):
            self._module.load()
        elif self._load_hook is not None:
            self._load_hook(self._module)
        self._fn = fn
        self.load_error = None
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
                "loads": self.loads, "last_load_ms": self.last_load_ms, "state": self.state}

    @property
    def state(self) -> str:
        if self.loaded:
            return "ready"
        return "loading" if self.loading else "failed" if self.load_error else "idle"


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


def is_gpu_oom(e: BaseException) -> bool:
    """CUDA out of memory, by class name so that torch is not imported here."""
    return type(e).__name__ == "OutOfMemoryError" or getattr(e, "oom", False)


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
        failed_before = engine.failed_loads
        with self._lock:
            if engine.failed_loads > failed_before and not engine.loaded:  # the load this call waited for failed
                raise engine.load_error  # type: ignore[misc]
            timing = CallTiming()
            try:
                return self._call_model(engine, args, timing), timing
            except Exception as e:  # noqa: BLE001
                if not is_gpu_oom(e):
                    raise
                log.warning("%s ran out of GPU memory, trying once more on its own: %s", engine.name, e)
            # Outside the except block: there, the traceback would keep the failed call's tensors alive.
            others = [n for n, x in self._loaded.items() if x is not engine and x.loaded]
            for name in others:
                self.unload(name)
            timing.unloaded += others
            self._release()
            return self._call_model(engine, args, timing), timing

    def start_loading(self, engines: list[Engine]) -> threading.Thread | None:
        """Load these model engines in the background, in order, as far as the budget keeps them all
        loaded. Returns the thread, or None when there is nothing to load (stubs, rules, OCR)."""
        todo, planned = [], self._planned_gib()
        for e in engines:
            if e.is_model and not e.loaded and planned + e.gib <= self.budget_gib:
                todo.append(e)
                planned += e.gib
        if not todo:
            return None
        for e in todo:
            e.loading = True

        def run() -> None:
            for e in todo:
                with self._lock:
                    if e.loaded:  # a request got here first
                        continue
                    log.info("loading model %s ...", e.name)
                    try:
                        ms = e.load()
                        self._loaded[e.name] = e
                        log.info("model %s is ready (%.0f s)", e.name, ms / 1000)
                        continue
                    except ModelLoadError as err:
                        log.error("model %s did not load, the app goes on without it: %s", e.name, err)
                    self._release()

        thread = threading.Thread(target=run, name="aitra-load-models", daemon=True)
        thread.start()
        return thread

    def _call_model(self, engine: Engine, args: tuple, timing: CallTiming) -> Any:
        if not engine.loaded:
            timing.unloaded += self._make_room(engine)
            timing.load_ms += engine.load()
        self._loaded[engine.name] = engine
        self._loaded.move_to_end(engine.name)
        t0 = time.perf_counter()
        try:
            return engine(*args)
        finally:
            timing.run_ms = round(timing.run_ms + (time.perf_counter() - t0) * 1000, 1)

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
