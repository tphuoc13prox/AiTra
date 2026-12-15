"""App pipeline: fallback chains, lazy one-at-a-time model loading, model-free engines, smoke CLI.

Everything runs on CPU with fakes; no model is loaded.
"""

import json
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aitra.app import engines as app_engines
from aitra.app import pipeline, smoke
from aitra.app.interfaces import Engines, ParseError, ReadError
from aitra.app.main import create_app
from aitra.app.models import Engine, ModelManager
from aitra.app.stubs import DEMO_RECEIPTS, read_receipt
from aitra.schema import Assignment, LineItem, Receipt, SplitInstruction

LAU = DEMO_RECEIPTS["lau"][1]
JPEG = b"\xff\xd8\xff\xe0fake-jpeg"


def eng(name, fn, gib=0.0):
    return Engine(name, fn=fn, gib=gib)


def rules():
    return Engine("rules", spec="aitra.app.engines:rules_parser")


def chains(readers, parsers, budget=4.5):
    return Engines(readers, parsers, ModelManager(budget, free_gib=lambda: None, release=lambda: None))


# ------------------------------------------------------------------ parser fallback


@pytest.mark.parametrize("bad", [
    lambda s, items: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
    lambda s, items: "{not json",
    lambda s, items: None,  # S3's parse_json_output gives None for unusable text
    lambda s, items: {"people": ["A"], "assignments": [{"item": 0, "people": ["Z"]}]},  # unknown person
    lambda s, items: SplitInstruction(people=["A"], assignments=[Assignment(item=9, people=["A"])]),  # no item 9
])
def test_parser_falls_back_to_rules(bad):
    e = chains([eng("stub", read_receipt)], [eng("llm", bad, gib=1.5), rules()])
    out = pipeline.parse(e, "Phước, Khôi, Nam chia đều, Nam bao", LAU)
    assert out.engine == "rules"
    assert [(a.engine, a.ok) for a in out.attempts] == [("llm", False), ("rules", True)]
    assert out.attempts[0].error and out.instruction.treats[0].payer == "Nam"


def test_parser_valid_json_string_is_accepted():
    instr = SplitInstruction(people=["A", "B"])
    e = chains([], [eng("llm", lambda s, items: instr.model_dump_json(), gib=1.5), rules()])
    out = pipeline.parse(e, "A, B chia đều", LAU)
    assert out.engine == "llm" and out.instruction == instr and len(out.attempts) == 1


def test_parser_all_fail_gives_user_message():
    e = chains([], [eng("llm", lambda s, items: None, gib=1.5), rules()])
    with pytest.raises(ParseError, match="tên"):
        pipeline.parse(e, "chia đều nha", LAU)


def test_split_endpoint_reports_fallback():
    def broken(sentence, items):
        raise RuntimeError("model crashed")

    c = TestClient(create_app(chains([eng("stub", read_receipt)], [eng("llm", broken, gib=1.5), rules()])))
    r = c.post("/api/split", json={"receipt": LAU.model_dump(), "sentence": "Phước, Khôi chia đều"}).json()
    assert r["engine"] == "rules"
    assert [(a["engine"], a["ok"]) for a in r["attempts"]] == [("llm", False), ("rules", True)]
    assert "model crashed" in r["attempts"][0]["error"]
    assert sum(s["amount"] for s in r["result"]["shares"]) == LAU.total


# ------------------------------------------------------------------ reader fallback and review


def test_reader_falls_back_and_reports_review():
    bad = DEMO_RECEIPTS["lau-doc-sai"][1]

    def vlm(path):
        raise ValueError("reader output is not a valid Receipt")  # like aitra.reader.infer.ReaderError

    e = chains([eng("vlm", vlm, gib=3.0), eng("ocr", lambda p: bad.model_dump())], [rules()])
    c = TestClient(create_app(e))
    r = c.post("/api/read", files={"image": ("b.jpg", JPEG, "image/jpeg")}).json()
    assert r["engine"] == "ocr" and [a["ok"] for a in r["attempts"]] == [False, True]
    assert r["review"] == "fix_one" and r["receipt"] == bad.model_dump(mode="json")


def test_inconsistent_receipt_is_not_replaced_by_fallback():
    calls = []
    bad = DEMO_RECEIPTS["lau-doc-sai"][1]
    e = chains([eng("vlm", lambda p: bad, gib=3.0), eng("ocr", lambda p: calls.append(p) or LAU)], [rules()])
    out = pipeline.read(e, Path("x.jpg"))
    assert out.engine == "vlm" and not calls  # the user fixes the line instead


def test_review_levels():
    from aitra.check import check

    assert pipeline.review(check(LAU)) == "ok"
    assert pipeline.review(check(DEMO_RECEIPTS["lau-doc-sai"][1])) == "fix_one"
    two_wrong = LAU.model_copy(update={"subtotal": LAU.subtotal + 7_000, "total": LAU.total + 13_000})  # no single edit fixes both
    assert pipeline.review(check(two_wrong)) == "check_lines"


def test_all_readers_fail_keeps_read_error_message():
    def ocr(path):
        raise ReadError("Ảnh mờ quá")

    e = chains([eng("vlm", lambda p: 42, gib=3.0), eng("ocr", ocr)], [rules()])
    with pytest.raises(ReadError, match="Ảnh mờ quá"):
        pipeline.read(e, Path("x.jpg"))


# ------------------------------------------------------------------ lazy, one-at-a-time models


class FakeModels:
    """Two fake model modules with load()/unload() hooks, registered in sys.modules."""

    def __init__(self, monkeypatch):
        self.log: list[str] = []
        for name in ("reader", "parser"):
            mod = types.ModuleType(f"fake_{name}")
            mod.load = lambda n=name: self.log.append(f"load {n}")
            mod.unload = lambda n=name: self.log.append(f"unload {n}")
            mod.run = lambda *a, n=name: self.log.append(f"run {n}") or n
            monkeypatch.setitem(sys.modules, f"fake_{name}", mod)

    def engines(self):
        return (Engine("vlm", spec="fake_reader:run", gib=3.0, check_import=False),
                Engine("llm", spec="fake_parser:run", gib=1.5, check_import=False))


def test_models_load_lazily_and_stay_when_they_fit(monkeypatch):
    f = FakeModels(monkeypatch)
    r, p = f.engines()
    m = ModelManager(4.5, free_gib=lambda: None, release=lambda: None)
    assert not r.loaded and not p.loaded
    _, t = m.call(r, "img")
    assert t.load_ms >= 0 and r.loads == 1
    m.call(p, "s")
    m.call(r, "img")
    assert f.log == ["load reader", "run reader", "load parser", "run parser", "run reader"]
    assert m.status()["loaded"] == ["llm", "vlm"] and m.status()["planned_gib"] == 4.5


def test_short_budget_unloads_the_other_model_first(monkeypatch):
    f = FakeModels(monkeypatch)
    r, p = f.engines()
    released = []
    m = ModelManager(4.0, free_gib=lambda: None, release=lambda: released.append(1))
    m.call(r, "img")
    _, t = m.call(p, "s")
    assert t.unloaded == ["vlm"] and not r.loaded and p.loaded
    _, t = m.call(r, "img")
    assert t.unloaded == ["llm"] and r.loads == 2
    assert f.log == ["load reader", "run reader", "unload reader", "load parser", "run parser",
                     "unload parser", "load reader", "run reader"]
    assert len(released) == 2


def test_low_free_memory_also_unloads(monkeypatch):
    f = FakeModels(monkeypatch)
    r, p = f.engines()
    free = {"gib": 10.0}
    m = ModelManager(99, free_gib=lambda: free["gib"], release=lambda: free.update(gib=5.0))
    m.call(r, "img")
    free["gib"] = 1.0  # something else took the card
    _, t = m.call(p, "s")
    assert t.unloaded == ["vlm"]


def test_module_cache_attribute_is_reset_without_unload_hook(monkeypatch):
    mod = types.ModuleType("fake_infer")
    mod._READER = None

    def read(path):
        mod._READER = mod._READER or object()
        return "r"

    mod.read_receipt = read
    monkeypatch.setitem(sys.modules, "fake_infer", mod)
    e = Engine("vlm", spec="fake_infer:read_receipt", gib=3.0, cache_attr="_READER", check_import=False)
    m = ModelManager(4.5, free_gib=lambda: None, release=lambda: None)
    m.call(e, "x")
    assert mod._READER is not None
    m.unload_all()
    assert mod._READER is None and not e.loaded


class OutOfMemoryError(RuntimeError):
    """Same class name as torch.OutOfMemoryError."""


def oom_until(ok_when):
    def fn(*_):
        if not ok_when():
            raise OutOfMemoryError("CUDA out of memory")
        return LAU
    return fn


def test_gpu_oom_unloads_the_other_model_and_retries():
    m = ModelManager(4.5, free_gib=lambda: None, release=lambda: None)
    other = Engine("llm", fn=lambda: "x", gib=2)
    m.call(other)
    out, timing = m.call(Engine("vlm", fn=oom_until(lambda: "llm" not in m._loaded), gib=2))
    assert out is LAU and timing.unloaded == ["llm"]


def test_reader_out_of_memory_does_not_blame_the_photo(tmp_path):
    engines = Engines([Engine("vlm", fn=oom_until(lambda: False), gib=2)], [],
                      ModelManager(4.5, free_gib=lambda: None, release=lambda: None))
    with pytest.raises(ReadError, match="thiếu bộ nhớ GPU"):
        pipeline.read(engines, tmp_path)
    engines.readers.append(Engine("ocr", fn=lambda _: LAU))
    out = pipeline.read(engines, tmp_path)
    assert out.engine == "ocr" and "OutOfMemoryError" in out.attempts[0].error


def test_known_model_specs_have_sizes():
    e = Engine("vlm", spec="aitra.reader.infer:read_receipt")
    assert e.is_model and e.gib == 2.4 and e.cache_attr == "_READER" and not e.loaded
    assert e.gib + Engine("llm", spec="aitra.parser.infer:parse_split").gib <= 4.5  # both stay loaded by default


def test_model_calls_run_one_at_a_time():
    active, peak = [0], [0]
    lock = threading.Lock()

    def slow(*a):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1

    m = ModelManager(4.5, free_gib=lambda: None, release=lambda: None)
    engines = [eng("vlm", slow, gib=3.0), eng("llm", slow, gib=1.5)]
    threads = [threading.Thread(target=m.call, args=(engines[i % 2], i)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 1


# ------------------------------------------------------------------ model-free engines


def test_rules_parser_adapter():
    instr = app_engines.rules_parser("Phước lẩu thái, Khôi bia tiger, còn lại chia đều", LAU.items)
    assert instr.people == ["Phước", "Khôi"]
    assert {a.item: a.people for a in instr.assignments} == {0: ["Phước"], 1: ["Khôi"]}
    # rules_v3: a name of several words is one person (v2 read four people here)
    instr = app_engines.rules_parser("Huy Sơn lẩu thái, Lan Anh bia tiger, còn lại chia đều", LAU.items)
    assert instr.people == ["Huy Sơn", "Lan Anh"]
    assert {a.item: a.people for a in instr.assignments} == {0: ["Huy Sơn"], 1: ["Lan Anh"]}
    with pytest.raises(ParseError, match="tên"):
        app_engines.rules_parser("chia đều nha", LAU.items)


def test_ocr_regex_reader_with_fake_ocr(monkeypatch, tmp_path):
    from PIL import Image

    from aitra.reader import ocr_regex

    img = tmp_path / "bill.png"
    Image.new("RGB", (40, 40), "white").save(img)
    lines = ["Quán Lẩu", "Lẩu thái 1 350.000", "Bia Tiger 6 x 150.000", "Tổng cộng 500.000"]
    boxes = [{"x0": 0, "y0": 30 * i, "x1": 200, "y1": 30 * i + 20, "text": t, "conf": 1.0} for i, t in enumerate(lines)]

    def fake_boxes(image, gpu=False):
        assert not gpu and image.size == (40, 40)
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # what S1's pin_cpu does
        return boxes

    monkeypatch.setattr(ocr_regex, "ocr_boxes", fake_boxes)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    r = app_engines.ocr_regex_reader(img)
    assert [i.amount for i in r.items] == [350_000, 150_000] and r.total == 500_000
    assert "CUDA_VISIBLE_DEVICES" not in os.environ  # GPU visible again for a later model

    monkeypatch.setattr(ocr_regex, "ocr_boxes", lambda image, gpu=False: [])
    with pytest.raises(ReadError):
        app_engines.ocr_regex_reader(img)


# ------------------------------------------------------------------ smoke CLI


def test_smoke_cli_with_stub_reader(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("AITRA_READER", raising=False)
    monkeypatch.delenv("AITRA_PARSER", raising=False)
    img = tmp_path / "bill.jpg"
    img.write_bytes(JPEG)
    assert smoke.main([str(img), "Phước, Khôi, Nam, Linh chia đều, Nam bao"]) == 0
    out = capsys.readouterr().out
    assert "== Receipt (stub)" in out and "NOT consistent (fix_one)" in out
    assert "Nam" in out and "== Instruction (rules)" in out and "parse" in out

    assert smoke.main([str(img), "Phước, Khôi chia đều", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["engines"] == {"reader": "stub", "parser": "rules"}
    assert sum(s["amount"] for s in d["result"]["shares"]) == d["receipt"]["total"]
    assert {"read", "check", "parse", "calc"} <= set(d["timings_ms"])


def test_smoke_cli_demo_and_errors(capsys):
    assert smoke.main(["--demo", "pho", "Phước, Khôi chia đều"]) == 0
    assert "== Receipt (demo:pho)" in capsys.readouterr().out
    assert smoke.main(["--demo", "pho", "chia đều nha"]) == 2
    assert "PARSE FAILED" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        smoke.main(["missing.jpg", "A, B chia đều"])
