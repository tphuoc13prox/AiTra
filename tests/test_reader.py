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
