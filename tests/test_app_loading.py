"""Models loaded in the background when the app starts. Fake engines on the CPU, no weights, no torch."""

import os
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aitra.app.interfaces import Engines, engines_from_env
from aitra.app.main import create_app
from aitra.app.models import Engine, ModelLoadError, ModelManager
from aitra.app.stubs import DEMO_RECEIPTS, parse_split

LAU = DEMO_RECEIPTS["lau"][1]
PHOTO = {"image": ("a.jpg", b"\xff\xd8\xff\xe0fake", "image/jpeg")}


@pytest.fixture
def fakes(monkeypatch):
    """Modules ``slow_reader`` and ``slow_parser`` whose load() waits for ``go`` and can be told to fail."""
    f = types.SimpleNamespace(go=threading.Event(), log=[], fail={})
    runs = {"reader": lambda path: LAU, "parser": parse_split}
    for name, run in runs.items():
        mod = types.ModuleType(f"slow_{name}")

        def load(name=name):
            f.log.append(name)
            assert f.go.wait(10)
            if name in f.fail:
                raise f.fail[name]

        mod.load, mod.run = load, run
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    def engines(*extra_readers, budget=4.5):
        return Engines([Engine("vlm", spec="slow_reader:run", gib=2.4, check_import=False), *extra_readers],
                       [Engine("llm", spec="slow_parser:run", gib=2.0, check_import=False),
                        Engine("rules", spec="aitra.app.engines:rules_parser")],
                       ModelManager(budget, free_gib=lambda: None, release=lambda: None))
    f.engines = engines
    yield f
    f.go.set()


def states(client):
    h = client.get("/api/health").json()
    return [e["state"] for e in h["readers"] + h["parsers"]]


def wait_for(cond):
    end = time.time() + 10
    while not cond():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


def test_page_opens_while_loading_and_requests_share_the_load(fakes):
    with TestClient(create_app(fakes.engines())) as client:
        assert client.get("/").status_code == 200
        assert states(client) == ["loading", "loading", "idle"]
        with ThreadPoolExecutor(3) as pool:
            reads = [pool.submit(client.post, "/api/read", files=PHOTO) for _ in range(2)]
            split = pool.submit(client.post, "/api/split", json={"receipt": LAU.model_dump(), "sentence": "Phước, Khôi chia đều"})
            time.sleep(0.2)
            assert not any(r.done() for r in (*reads, split))
            fakes.go.set()
            assert [r.result().json()["engine"] for r in reads] == ["vlm", "vlm"]
            assert split.result().json()["engine"] == "llm"
        wait_for(lambda: states(client) == ["ready", "ready", "idle"])
    assert sorted(fakes.log) == ["parser", "reader"]  # each loaded once


def test_failed_load_keeps_the_app_up_on_its_fallbacks(fakes):
    fakes.fail = {"reader": RuntimeError("no file"), "parser": SystemExit("GPU BUSY")}
    with TestClient(create_app(fakes.engines(Engine("ocr", fn=lambda p: LAU)))) as client:
        with ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(client.post, "/api/read", files=PHOTO)
            time.sleep(0.2)
            fakes.go.set()
            assert waiting.result().json()["engine"] == "ocr"
        wait_for(lambda: states(client) == ["failed", "ready", "failed", "idle"])
        assert fakes.log.count("reader") == 1  # the waiting request did not load again
        r = client.post("/api/split", json={"receipt": LAU.model_dump(), "sentence": "Phước, Khôi chia đều"}).json()
        assert r["by_rules"] and "GPU BUSY" in r["attempts"][0]["error"]
        fakes.fail = {}  # e.g. the GPU is free again: a later request tries once more
        assert client.post("/api/read", files=PHOTO).json()["engine"] == "vlm"
        assert states(client)[0] == "ready"


def test_failed_reader_without_fallback_does_not_blame_the_photo(fakes):
    fakes.fail = {"reader": RuntimeError("no file")}
    fakes.go.set()
    with TestClient(create_app(fakes.engines())) as client:
        r = client.post("/api/read", files=PHOTO)
        assert r.status_code == 422 and "nạp được model" in r.json()["detail"]


def test_unreadable_file_is_named_as_such(tmp_path):
    from aitra.app import pipeline
    from aitra.app.interfaces import ReadError
    from aitra.reader.data import open_image

    photo = tmp_path / "a.heic"
    photo.write_bytes(b"not an image")
    with pytest.raises(ReadError, match="HEIC"):
        pipeline.read(Engines([Engine("vlm", fn=open_image)], []), photo)


def test_only_what_fits_the_budget_is_loaded_at_start(fakes):
    fakes.go.set()
    engines = fakes.engines(budget=3.0)
    engines.start_loading().join(10)
    assert engines.readers[0].loaded and fakes.log == ["reader"]


def test_load_error_says_when_memory_ran_out(fakes):
    fakes.fail = {"reader": type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory")}
    fakes.go.set()
    with pytest.raises(ModelLoadError) as e:
        fakes.engines().readers[0].load()
    assert e.value.oom


def test_reader_is_built_from_the_adapter_setting(monkeypatch):
    """The app builds S1's Reader itself, from app_adapter() at load time, and not next to another GPU job."""
    from aitra.parser import model as parser_model
    from aitra.reader import infer

    built, busy = [], ["123, python.exe"]
    monkeypatch.setattr(infer, "_READER", None)
    monkeypatch.setattr(infer, "app_adapter", lambda: Path("adapter-of-today"))
    monkeypatch.setattr(infer, "Reader", lambda adapter: built.append(adapter) or "reader")
    monkeypatch.setattr(parser_model, "other_gpu_python", lambda: busy)
    e = Engine("vlm", spec="aitra.reader.infer:read_receipt")
    with pytest.raises(ModelLoadError, match="GPU BUSY"):
        e.load()
    busy.clear()
    e.load()
    assert built == [Path("adapter-of-today")] and infer._READER == "reader" and e.state == "ready"


def test_default_start_loads_nothing_and_never_imports_torch(monkeypatch):
    for k in ("AITRA_READER", "AITRA_PARSER"):
        monkeypatch.delenv(k, raising=False)
    assert engines_from_env().start_loading() is None
    code = ("import sys; from fastapi.testclient import TestClient; from aitra.app.main import create_app\n"
            "with TestClient(create_app()) as c:\n"
            "    c.post('/api/read', files={'image': ('a.jpg', b'x')}); s = c.get('/api/demo/lau').json()['receipt']\n"
            "    assert c.post('/api/split', json={'receipt': s, 'sentence': 'Phước, Khôi chia đều'}).status_code == 200\n"
            "assert 'torch' not in sys.modules")
    src = Path(__file__).parents[1] / "src"
    subprocess.run([sys.executable, "-X", "utf8", "-c", code], check=True, env={**os.environ, "PYTHONPATH": str(src)}, timeout=60)
