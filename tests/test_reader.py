"""CPU tests for aitra.reader (prompt, target format, JSON extraction, framing, labels, checkpoints).

Tests that need S2's data or the Qwen2-VL processor files skip when those are not present.
The instruction string used here is a test placeholder, never training data.
"""

from __future__ import annotations

import json
import random

import pytest
from PIL import Image

from aitra.reader import prompt as P
from aitra.reader.data import FRAME_WIDTH_FRAC, SYN_V1, frame_receipt, frame_rng, load_split, maybe_frame
from aitra.reader.train import epoch_order, latest_checkpoint, total_optimizer_steps
from aitra.schema import LineItem, Receipt

PLAN_SKELETON = ('{"merchant":null,"items":[{"name":"","quantity":1,"unit_price":null,"amount":0}],'
                 '"subtotal":null,"discount":0,"service_fee":0,"vat":0,"vat_included":false,"total":0}')
HAS_DATA = (SYN_V1 / "splits" / "train.txt").exists()


def _receipt() -> Receipt:
    return Receipt(merchant="Quán {Ốc} \"Đêm\"", items=[
        LineItem(name="Bia Sài Gòn", quantity=2.0, unit_price=25000, amount=50000),
        LineItem(name="Tôm nướng", quantity=1.5, amount=180000),
    ], subtotal=230000, discount=10000, service_fee=0, vat=17600, total=237600)


def test_key_skeleton_matches_plan():
    assert P.key_skeleton() == PLAN_SKELETON


def test_format_target_compact_ints_no_schema_version():
    t = P.format_target(_receipt())
    assert "schema_version" not in t and ": " not in t and ", " not in t
    d = json.loads(t)
    assert d["items"][0]["quantity"] == 2 and isinstance(d["items"][0]["quantity"], int)
    assert d["items"][1]["quantity"] == 1.5
    assert list(d) == [k for k in Receipt.model_fields if k != "schema_version"]
    back = Receipt.model_validate(d)
    assert back.model_dump(exclude={"schema_version"}) == _receipt().model_dump(exclude={"schema_version"})


@pytest.mark.parametrize("wrap", [
    "{t}", "```json\n{t}\n```", "Đây là kết quả: {t} xong.", '{{"bad": 1}} rồi {t}', "{{not json}} {t}",
])
def test_extract_receipt_finds_first_valid(wrap):
    t = P.format_target(_receipt())
    r = P.extract_receipt(wrap.format(t=t))
    assert r is not None and r.model_dump(exclude={"schema_version"}) == _receipt().model_dump(exclude={"schema_version"})


@pytest.mark.parametrize("text", ["", "no json here", '{"items": []}', '{"items": [{"name": "x"', "{{{"])
def test_extract_receipt_none(text):
    assert P.extract_receipt(text) is None


def test_missing_instruction_refuses(tmp_path):
    with pytest.raises(P.MissingInstruction):
        P.load_instruction(tmp_path / "nope.txt")
    (tmp_path / "empty.txt").write_text("  \n", encoding="utf-8")
    with pytest.raises(P.MissingInstruction):
        P.load_instruction(tmp_path / "empty.txt")


def test_frame_receipt_geometry_and_determinism():
    img = Image.new("RGB", (500, 900), "white")
    for k in range(30):
        out = frame_receipt(img, frame_rng(1207, 0, f"id{k}"))
        frac = img.width / out.width
        assert FRAME_WIDTH_FRAC[0] - 0.01 <= frac <= FRAME_WIDTH_FRAC[1] + 0.01
        assert out.height >= img.height
    a = frame_receipt(img, frame_rng(1207, 1, "x"))
    b = frame_receipt(img, frame_rng(1207, 1, "x"))
    assert a.size == b.size and a.tobytes() == b.tobytes()


def test_maybe_frame_probability():
    img = Image.new("RGB", (60, 100), "white")
    n = sum(maybe_frame(img, 1207, 0, f"syn-{k}")[1] for k in range(400))
    assert 160 <= n <= 240  # p = 0.5


def test_epoch_order_and_steps():
    assert epoch_order(10, 1207, 0) == epoch_order(10, 1207, 0)
    assert epoch_order(10, 1207, 0) != epoch_order(10, 1207, 1)
    assert sorted(epoch_order(10, 1207, 0)) == list(range(10))
    assert total_optimizer_steps(4001, {"epochs": 2, "grad_accum": 8}) == 1002


def test_latest_checkpoint_refuses_other_config(tmp_path):
    for step, h in [(50, "aaa"), (100, "aaa")]:
        d = tmp_path / f"step-{step:05d}"
        d.mkdir()
        (d / "state.json").write_text(json.dumps({"opt_step": step, "config_hash": h}), encoding="utf-8")
        (d / "trainer_state.pt").write_bytes(b"x")
    assert latest_checkpoint(tmp_path, "aaa").name == "step-00100"
    with pytest.raises(SystemExit):
        latest_checkpoint(tmp_path, "bbb")
    (tmp_path / ".tmp-step-00150").mkdir()  # incomplete save is ignored
    assert latest_checkpoint(tmp_path, "aaa").name == "step-00100"


@pytest.mark.skipif(not HAS_DATA, reason="S2 synthetic v1 data not present")
def test_all_labels_round_trip_through_target_format():
    for split in ("train", "dev"):
        for s in load_split(split):
            back = Receipt.model_validate(json.loads(P.format_target(s.receipt)))
            assert back.model_dump(exclude={"schema_version"}) == s.receipt.model_dump(exclude={"schema_version"}), s.id


def _processor_or_skip():
    try:
        from aitra.reader.model import load_processor

        return load_processor(768)
    except Exception as e:  # files not cached / offline
        pytest.skip(f"Qwen2-VL processor not available: {e}")


def test_label_alignment_cpu():
    from aitra.reader.data import training_example

    proc = _processor_or_skip()
    rec = _receipt()
    img = frame_receipt(Image.new("RGB", (400, 700), "white"), random.Random(0))
    ex = training_example(proc, img, rec, "TEST-INSTRUCTION", 768)
    ids, labels = ex["input_ids"][0], ex["labels"][0]
    tgt = (labels != -100).nonzero(as_tuple=True)[0]
    assert bool((labels[tgt] == ids[tgt]).all())
    assert bool((tgt[1:] - tgt[:-1] == 1).all()) and int(tgt[-1]) == len(ids) - 1
    assert proc.tokenizer.decode(ids[tgt]) == P.format_target(rec) + "<|im_end|>"
    assert proc.tokenizer.decode(ids[int(tgt[0]) - 3:int(tgt[0])]).endswith("assistant\n")
    assert ex["image_tokens"] <= 768
    prompt_text = proc.tokenizer.decode(ids[: int(tgt[0])])
    assert "TEST-INSTRUCTION\n" + PLAN_SKELETON in prompt_text


def test_maybe_frame_skips_photo_samples():
    img = Image.new("RGB", (60, 100), "white")
    for k in range(50):
        out, framed = maybe_frame(img, 1207, 0, f"syn-{k}", "photo")
        assert not framed and out is img
    assert sum(maybe_frame(img, 1207, 0, f"syn-{k}", "heavy")[1] for k in range(50)) == \
        sum(maybe_frame(img, 1207, 0, f"syn-{k}")[1] for k in range(50))


def test_noise_levels_from_meta(tmp_path):
    from aitra.reader.data import noise_levels

    assert noise_levels(tmp_path) == {}
    (tmp_path / "meta.jsonl").write_text(
        json.dumps({"id": "a", "noise": {"level": "photo"}}) + "\n" + json.dumps({"id": "b", "noise": {}}) + "\n",
        encoding="utf-8")
    assert noise_levels(tmp_path) == {"a": "photo", "b": None}


def test_select_steps():
    from aitra.reader.train import select_steps

    assert select_steps(1198, [0.5, 1.0]) == {599, 1198}
    assert select_steps(1197, [0.5, 1.0]) == {599, 1197}


HAS_V2 = (SYN_V1.parent / "v2" / "splits" / "train.txt").exists()


@pytest.mark.skipif(not (HAS_DATA and HAS_V2), reason="S2 synthetic v1/v2 data not present")
def test_training_pool_matches_amendment():
    from aitra.reader.config import load_config
    from aitra.reader.data import training_pool

    cfg = load_config()
    pool = training_pool(cfg["data"]["train"])
    assert len(pool) == 7583 + 2000 and len({s.id for s in pool}) == len(pool)
    assert pool == training_pool(cfg["data"]["train"])  # deterministic
    v1 = [s for s in pool if s.id.startswith("syn-v1-")]
    assert len(v1) == 2000 and all(s.noise_level in {"none", "light", "heavy"} for s in v1)
    assert sum(s.noise_level == "photo" for s in pool) == 6402
    assert total_optimizer_steps(len(pool), cfg) == 1198


INSTRUCTION_SHA256 = "79a230dd59f158660378f007a4f8d3c866bf55da8b7339405879cf613ec0c17a"


def test_instruction_frozen_byte_for_byte():
    import hashlib
    import unicodedata

    from aitra.reader.config import load_config

    assert unicodedata.is_normalized("NFC", P.INSTRUCTION)
    assert hashlib.sha256(P.INSTRUCTION.encode("utf-8")).hexdigest() == INSTRUCTION_SHA256
    assert P.load_instruction() == P.INSTRUCTION
    assert load_config()["instruction_sha256"] == INSTRUCTION_SHA256
    assert P.user_text(P.INSTRUCTION) == P.INSTRUCTION + "\n" + PLAN_SKELETON


def test_fit_check_worst_target_is_768_tokens():
    import importlib.util
    from pathlib import Path

    from aitra.reader.data import target_ids

    proc = _processor_or_skip()
    spec = importlib.util.spec_from_file_location(
        "fit_check", Path(__file__).resolve().parents[1] / "experiments" / "reader_ft" / "fit_check.py")
    fc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fc)
    from aitra.reader.data import Sample

    long_rec = Receipt(items=[LineItem(name=f"Món số {k} đặc biệt", quantity=2, unit_price=45000, amount=90000)
                              for k in range(40)], total=3600000)
    samples = [Sample("a", Path("a.jpg"), long_rec), Sample("b", Path("b.jpg"), _receipt())]
    t = fc.worst_target(proc.tokenizer, samples)
    assert len(t) == 768 and t[-1] == proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert len(target_ids(proc.tokenizer, long_rec)) > 0


def test_infer_resume_helpers(tmp_path):
    from aitra.reader.infer import existing_prediction_ok, prediction_record, write_prediction

    write_prediction(tmp_path, prediction_record("a", _receipt(), "raw text", 1.23))
    assert existing_prediction_ok(tmp_path, "a")
    assert not list(tmp_path.glob("*.tmp"))
    (tmp_path / "b.json").write_text('{"id": "b", "raw": "cut', encoding="utf-8")  # truncated by a hard stop
    assert not existing_prediction_ok(tmp_path, "b")
    assert not existing_prediction_ok(tmp_path, "c")
    (tmp_path / "d.json").write_text('{"id": "x", "raw": "", "latency_s": 1}', encoding="utf-8")
    assert not existing_prediction_ok(tmp_path, "d")
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["a.json", "b.json", "d.json"]


def _tiny_qwen2vl():
    """Random 10M-parameter Qwen2-VL with the real processor's token ids, for CPU generation tests."""
    import torch
    from transformers import AutoConfig, Qwen2VLForConditionalGeneration

    from aitra.reader.model import MODEL_ID, REVISION

    cfg = AutoConfig.from_pretrained(MODEL_ID, revision=REVISION)
    v, t = cfg.vision_config, cfg.text_config
    v.depth, v.embed_dim, v.num_heads, v.mlp_ratio, v.hidden_size = 1, 32, 2, 2, 64
    t.hidden_size, t.num_hidden_layers, t.num_attention_heads, t.num_key_value_heads, t.intermediate_size = 64, 2, 4, 2, 128
    t.rope_scaling = {"type": "mrope", "rope_type": "default", "mrope_section": [2, 3, 3]}
    for c in (cfg, v, t):
        c.initializer_range = 0.5  # large weights so the greedy tokens depend on the input
    torch.manual_seed(0)
    return Qwen2VLForConditionalGeneration(cfg).float().eval()


def test_batched_greedy_matches_batch_one_cpu():
    """Left-padded batches give the same greedy tokens as batch 1 (amendment 2026-12-11, speed only)."""
    import torch
    from PIL import ImageDraw

    from aitra.reader.data import prompt_inputs, prompt_inputs_batch
    from aitra.reader.infer import generate_raw

    proc = _processor_or_skip()
    side = proc.tokenizer.padding_side
    model = _tiny_qwen2vl()
    imgs = []
    for k, size in enumerate([(300, 500), (1000, 1400), (420, 380)]):  # 256, 768 and 256 image tokens
        im = Image.new("RGB", size, (255, 255 - 40 * k, 255))
        ImageDraw.Draw(im).text((10, 10 + 30 * k), f"BILL {k}", fill="black")
        imgs.append(im)
    one = prompt_inputs(proc, imgs[0], "TEST", 768)
    one_b = prompt_inputs_batch(proc, imgs[:1], "TEST", 768)
    assert set(one) == set(one_b) and all(bool((one[k] == one_b[k]).all()) for k in one)  # batch 1 unchanged
    enc = prompt_inputs_batch(proc, imgs, "TEST", 768)
    pads = (enc["attention_mask"] == 0).sum(1).tolist()
    assert max(pads) > 400 and bool((enc["attention_mask"][:, -1] == 1).all())  # real left padding
    assert proc.tokenizer.padding_side == side  # restored after batching

    gen = dict(max_new_tokens=10, do_sample=False, output_scores=True, return_dict_in_generate=True)
    with torch.inference_mode():
        gb = model.generate(**enc, **gen)
        for i, im in enumerate(imgs):
            e1 = prompt_inputs_batch(proc, [im], "TEST", 768)
            g1 = model.generate(**e1, **gen)
            assert g1.sequences[0, e1["input_ids"].shape[1]:].tolist() == \
                gb.sequences[i, enc["input_ids"].shape[1]:].tolist()
            for s1, sb in zip(g1.scores, gb.scores):
                assert float((s1[0] - sb[i]).abs().max()) <= 1e-3 * float(s1[0].abs().max())
    dec = {"max_new_tokens": 10, "do_sample": False, "repetition_penalty": 1.0}
    raws = generate_raw(model, proc, imgs, "TEST", 768, dec, device="cpu")
    assert raws == [generate_raw(model, proc, [im], "TEST", 768, dec, device="cpu")[0] for im in imgs]


def test_select_loss_rule(tmp_path):
    """Amendment 2026-12-11: token-weighted set loss, mean of sets, lower wins, tie (< 0.001) to the later step."""
    from aitra.reader.select_loss import choose, read_done, set_loss

    s = set_loss([{"loss_sum": 10.0, "target_tokens": 100}, {"loss_sum": 1.0, "target_tokens": 300}])
    assert s["n"] == 2 and s["target_tokens"] == 400 and abs(s["loss"] - 11.0 / 400) < 1e-12
    assert choose({599: 0.30, 1198: 0.35}) == 599
    assert choose({599: 0.35, 1198: 0.30}) == 1198
    assert choose({599: 0.3000, 1198: 0.3009}) == 1198  # within 0.001: the later checkpoint
    assert choose({599: 0.3000, 1198: 0.3011}) == 599
    p = tmp_path / "step.jsonl"
    p.write_text('{"dataset": "v1", "id": "a", "target_tokens": 5, "loss_sum": 1.5}\n{"dataset": "v1", "id": "b", "tar',
                 encoding="utf-8")
    assert list(read_done(p)) == [("v1", "a")]


def test_select_loss_hold(tmp_path):
    """Coordinator hold: with the hold file present the CLI exits 75 before torch is imported."""
    import os
    import subprocess
    import sys

    from aitra.reader.select_loss import HELD_EXIT, held

    hold = tmp_path / "scratch" / "HOLD_S1"
    assert not held(hold)
    hold.parent.mkdir()
    hold.write_text("hold", encoding="utf-8")
    assert held(hold)
    env = {**os.environ, "AITRA_DATA": str(tmp_path), "PYTHONPATH": "src"}
    code = "import sys, runpy; runpy.run_module('aitra.reader.select_loss', run_name='__main__')"
    probe = code + "\n"
    r = subprocess.run([sys.executable, "-c", "import sys\ntry:\n    exec(%r)\nfinally:\n    print('TORCH', 'torch' in sys.modules)" % probe],
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == HELD_EXIT, r.stderr
    assert "HELD:" in r.stdout and "TORCH False" in r.stdout


def test_read_receipt_adapter_choice(tmp_path, monkeypatch):
    """Frozen checkpoint by default, AITRA_READER_ADAPTER overrides, missing raises, zero-shot only for "none"."""
    from PIL import Image

    from aitra.reader import infer

    def adapter(name):
        d = tmp_path / name
        d.mkdir()
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")
        (d / "adapter_model.safetensors").write_bytes(b"x")
        return d

    loaded = []

    class FakeReader:
        def __init__(self, adapter):
            loaded.append(adapter)

        def read(self, image):
            return None, "raw", 0.0

    assert infer.FINAL_ADAPTER.parts[-3:] == ("reader", "reader-ft", "step-01198")
    img = tmp_path / "bill.png"
    Image.new("RGB", (8, 8)).save(img)
    monkeypatch.setattr(infer, "Reader", FakeReader)
    monkeypatch.setattr(infer, "_READER", None)

    def use(value):
        infer._READER = None
        loaded.clear()
        if value is None:
            monkeypatch.delenv(infer.ADAPTER_ENV, raising=False)
        else:
            monkeypatch.setenv(infer.ADAPTER_ENV, str(value))
        with pytest.raises(infer.ReaderError):  # the fake output is unparseable; the adapter was chosen before
            infer.read_receipt(img)
        return loaded[0]

    frozen, other = adapter("frozen"), adapter("other")
    monkeypatch.setattr(infer, "FINAL_ADAPTER", frozen)
    assert use(None) == frozen
    assert use(" ") == frozen  # blank is not a request for zero-shot
    assert use(other) == other
    assert use("none") is None and use("NONE") is None

    (other / "adapter_model.safetensors").unlink()
    for value, default in ((tmp_path / "nowhere", frozen), (other, frozen), ("", tmp_path / "final")):
        infer._READER = None
        loaded.clear()
        monkeypatch.setenv(infer.ADAPTER_ENV, str(value))
        monkeypatch.setattr(infer, "FINAL_ADAPTER", default)
        with pytest.raises(FileNotFoundError, match="AITRA_READER_ADAPTER"):
            infer.read_receipt(img)
        assert loaded == [] and infer._READER is None
