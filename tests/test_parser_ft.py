"""parser-ft code (CPU only): prompt, skeleton, label mask, collate, loss, data round trip, judge order."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from aitra.parser.ft_data import IGNORE, SPLITS_DIR, Pair, collate, encode, encode_all, gold_record, load_pairs
from aitra.parser.infer import judge_order, rules_parse, verified
from aitra.parser.llm_prompt import END, MissingInstruction, key_skeleton, load_instruction, target_text, user_text
from aitra.parser.prompt import target_json
from aitra.schema import Assignment, LineItem, SplitInstruction, Treat


class FakeTok:
    """Character-level stand-in for a chat tokenizer."""

    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False, **kw):
        return {"input_ids": [ord(c) for c in text]}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert enable_thinking is False and add_generation_prompt and not tokenize
        return "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs) + "<assistant>"


def _pair() -> Pair:
    items = [LineItem(name="Lẩu thái", quantity=1, amount=0), LineItem(name="Bia Tiger", quantity=3, amount=0)]
    truth = SplitInstruction(people=["Nam", "Vy"], assignments=[Assignment(item=1, people=["Nam", "Vy"], units=[2, 1])],
                             treats=[Treat(payer="Nam", items=[0])])
    return Pair("x1", items, "Nam bao lẩu, bia Nam 2 Vy 1", truth)


def test_key_skeleton_is_generated_from_schema():
    sk = json.loads(key_skeleton())
    assert set(sk) == set(SplitInstruction.model_fields) - {"schema_version"}
    assert set(sk["assignments"][0]) == set(Assignment.model_fields)
    assert set(sk["treats"][0]) == set(Treat.model_fields)
    SplitInstruction.model_validate(sk)


def test_instruction_must_come_from_file(tmp_path: Path):
    with pytest.raises(MissingInstruction):
        load_instruction(tmp_path / "instruction_vi.txt")
    (tmp_path / "instruction_vi.txt").write_text("  Câu của Phước.\n", encoding="utf-8")
    assert load_instruction(tmp_path / "instruction_vi.txt") == "Câu của Phước."


def test_user_text_layout():
    p = _pair()
    u = user_text("INSTR", p.sentence, p.items)
    lines = u.split("\n")
    assert lines[0] == "INSTR" and lines[1] == key_skeleton() and lines[2] == "Món:"
    assert "1. Bia Tiger x3" in lines and lines[-2:] == ["Câu:", p.sentence]


def test_label_mask_covers_only_the_target():
    tok, p = FakeTok(), _pair()
    e = encode(tok, p, "INSTR")
    tgt = [ord(c) for c in target_text(p.truth)]
    assert e.labels[-len(tgt):] == tgt and all(x == IGNORE for x in e.labels[:-len(tgt)])
    assert e.input_ids[-len(tgt):] == tgt and e.n_target == len(tgt)
    assert target_text(p.truth).endswith(END)


def test_encode_all_drops_too_long():
    tok, p = FakeTok(), _pair()
    n = len(encode(tok, p, "I").input_ids)
    kept, dropped = encode_all(tok, [p], "I", n)
    assert len(kept) == 1 and not dropped
    kept, dropped = encode_all(tok, [p], "I", n - 1)
    assert not kept and dropped == ["x1"]


def test_collate_right_pads():
    tok, p = FakeTok(), _pair()
    a = encode(tok, p, "I")
    b = encode(tok, p, "a longer instruction")
    ids, att, lab = collate([a, b], 0)
    assert ids.shape == lab.shape == att.shape == (2, len(b.input_ids))
    assert int(att[0].sum()) == len(a.input_ids) and (lab[0, len(a.input_ids):] == IGNORE).all()


def test_target_loss_is_mean_of_per_example_means():
    torch = pytest.importorskip("torch")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from aitra.parser.model import target_loss

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=64)
    m = Qwen3ForCausalLM(cfg).eval()
    ids = torch.randint(1, 50, (2, 10))
    att = torch.ones_like(ids)
    lab = torch.full_like(ids, IGNORE)
    lab[0, 7:] = ids[0, 7:]  # 3 target tokens
    lab[1, 4:] = ids[1, 4:]  # 6 target tokens
    got = target_loss(m, ids, att, lab)
    logits = m(input_ids=ids, attention_mask=att).logits.float()
    per = []
    for i in range(2):
        mask = lab[i, 1:] != IGNORE
        per.append(torch.nn.functional.cross_entropy(logits[i, :-1][mask], lab[i, 1:][mask]))
    assert torch.allclose(got, torch.stack(per).mean(), atol=1e-5)


def test_judge_order_is_fixed():
    ps = [Pair(f"p{i}", [], "", SplitInstruction(people=["A"])) for i in range(20)]
    a = [p.id for p in judge_order(ps, 1209)]
    b = [p.id for p in judge_order(list(reversed(ps)), 1209)]
    assert a == b and sorted(a) == sorted(p.id for p in ps) and a != sorted(a)


def test_rules_prediction_and_verified():
    items = [LineItem(name="Phở bò", quantity=1, amount=0), LineItem(name="Trà đá", quantity=1, amount=0)]
    truth = SplitInstruction(people=["Phước", "Nam"], treats=[Treat(payer="Phước", items=[1])])
    pred = rules_parse("Phước với Nam, Phước bao nước", items)
    assert pred is not None and verified(pred, truth, [1, 1])
    assert not verified(None, truth, [1, 1])
    assert verified(truth, truth, [1, 1])


DATA = SPLITS_DIR / "pairs_train.jsonl"


@pytest.mark.skipif(not DATA.exists(), reason="split-data-gen v1 not on this machine")
def test_every_pair_round_trips_and_gold_is_valid():
    for split in ("train", "dev", "dev_unseen"):
        for p in load_pairs(split):
            assert SplitInstruction.model_validate_json(target_json(p.truth)) == p.truth
            g = gold_record(p)
            assert len(g["quantities"]) == len(p.items)


HF_CACHE = Path(os.environ.get("HF_HOME", "D:/AiTraData/hf")) / "hub"  # passed on, so both look in one place


@pytest.mark.skipif(not (DATA.exists() and (HF_CACHE / "models--Qwen--Qwen3-1.7B").exists()),
                    reason="needs the data and the parser's tokenizer")
def test_512_tokens_drop_nothing():
    from transformers import AutoTokenizer

    from aitra.parser.model import load_config

    cfg = load_config()
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"], cache_dir=HF_CACHE, local_files_only=True)
    for split in ("train", "dev", "dev_unseen", "pending"):
        kept, dropped = encode_all(tok, load_pairs(split), load_instruction(), cfg["max_seq_len"])
        assert not dropped, (split, dropped[:5])


INSTRUCTION_SHA256 = "17f30a3f0b72a70dd1f8b83f3c0ba3ce6a0d8e10a2900f17abd656b97978cdd4"


def test_phuoc_instruction_is_pinned():
    # Written by Phuoc, approved 2026-12-11 (parser-ft-plan Amendment 2026-12-11b). UTF-8, NFC, one line,
    # no BOM, no trailing newline; the loader strips surrounding whitespace, so the hash is the same either way.
    import hashlib
    import unicodedata

    from aitra.parser.llm_prompt import INSTRUCTION_PATH, instruction_sha256

    raw = INSTRUCTION_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == INSTRUCTION_SHA256
    assert instruction_sha256() == INSTRUCTION_SHA256
    text = raw.decode("utf-8")
    assert unicodedata.normalize("NFC", text) == text and "\n" not in text and not text.endswith(".")


def test_cpu_smoke_knobs_cannot_reach_the_real_config():
    from aitra.parser.model import CONFIG_PATH, CPU_SMOKE, load_config

    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg = load_config()
    for key in ("cpu_smoke", *CPU_SMOKE):
        assert key not in raw and key not in cfg
    assert cfg["max_seq_len"] == 512 and cfg["effective_batch"] == 16


def test_smoke_truncate_keeps_the_boundary_and_target_tokens():
    from aitra.parser.ft_data import Encoded, smoke_truncate

    e = Encoded("x", list(range(100)), [IGNORE] * 80 + list(range(80, 100)))
    t = smoke_truncate(e, 64, 16)
    assert len(t.input_ids) == 64 and t.input_ids == list(range(32, 96))
    assert t.labels[:48] == [IGNORE] * 48 and t.labels[48:] == list(range(80, 96)) == t.input_ids[48:]
    short = smoke_truncate(Encoded("y", [1, 2, 3], [IGNORE, 2, 3]), 64, 16)
    assert short.input_ids == [1, 2, 3] and short.labels == [IGNORE, 2, 3]


@pytest.fixture
def fake_llm(monkeypatch):
    """infer.LLMParser without weights: canned raw outputs, decoded by the real parse_json_output."""
    from aitra.parser import infer, model
    from aitra.parser.prompt import parse_json_output

    class Fake:
        made: list = []
        raw = '```json\n{"people":["An","Bình"],"assignments":[{"item":0,"people":["An"]}]}\n```'

        def __init__(self, cfg, adapter, batch_size):
            self.made.append((adapter, batch_size))

        def parse_batch(self, pairs):
            return [(parse_json_output(self.raw, len(p.items)), self.raw, 0.0) for p in pairs]

    Fake.made = []
    monkeypatch.setattr(infer, "LLMParser", Fake)
    monkeypatch.setattr(infer, "_PARSER", None)
    monkeypatch.setattr(model, "gpu_guard", lambda cap: {"cap_gib": cap})
    monkeypatch.setenv(infer.ADAPTER_ENV, "none")
    return Fake


APP_ITEMS = [LineItem(name="Lẩu thái", quantity=1, amount=250000), LineItem(name="Trà đá", quantity=2, amount=10000)]


def test_app_parse_split_loads_once_and_reloads_after_unload(fake_llm):
    from aitra.parser import infer

    assert fake_llm.made == []  # importing the module loads nothing
    for _ in range(2):
        got = infer.parse_split("An lẩu thái, còn lại chia đều An Bình", APP_ITEMS)
        assert isinstance(got, SplitInstruction) and got.people == ["An", "Bình"]
    assert fake_llm.made == [(None, 1)]
    infer.unload()
    infer.unload()  # harmless when nothing is loaded
    assert infer._PARSER is None
    infer.load()
    assert len(fake_llm.made) == 2


@pytest.mark.parametrize("raw", ["không phải JSON", '{"people":["An"',
                                 '{"people":["An"],"assignments":[{"item":7,"people":["An"]}]}'])
def test_app_parse_split_raises_on_invalid_output(fake_llm, raw):
    from aitra.parser import ParseError, infer

    fake_llm.raw = raw
    with pytest.raises(ParseError):
        infer.parse_split("An lẩu thái", APP_ITEMS)


def test_app_parse_split_refuses_empty_input_without_loading(fake_llm):
    from aitra.parser import ParseError, infer

    for sentence, items in (("  ", APP_ITEMS), ("An lẩu thái", [])):
        with pytest.raises(ParseError):
            infer.parse_split(sentence, items)
    assert fake_llm.made == []


def test_app_adapter_comes_from_the_environment(fake_llm, monkeypatch, tmp_path: Path):
    from aitra.parser import infer

    monkeypatch.setenv(infer.ADAPTER_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError):
        infer.load()
    assert fake_llm.made == []
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):  # a config without weights
        infer.load()
    (tmp_path / "adapter_model.safetensors").write_bytes(b"")
    infer.load()
    assert fake_llm.made == [(tmp_path, 1)]


@pytest.mark.parametrize("value", [None, "", "  "])
def test_app_adapter_defaults_to_the_frozen_checkpoint(fake_llm, monkeypatch, tmp_path: Path, value):
    """Unset or empty must never mean zero-shot: the frozen FT-2, or an error when it is missing."""
    from aitra.parser import infer

    if value is None:
        monkeypatch.delenv(infer.ADAPTER_ENV)
    else:
        monkeypatch.setenv(infer.ADAPTER_ENV, value)
    assert infer.FINAL_ADAPTER.parts[-3:] == ("parser", "ft2", "step-00740")
    monkeypatch.setattr(infer, "FINAL_ADAPTER", tmp_path)
    with pytest.raises(FileNotFoundError, match="parser adapter not found"):
        infer.parse_split("An phở", APP_ITEMS)
    assert fake_llm.made == []
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        (tmp_path / name).write_bytes(b"{}")
    infer.load()
    assert fake_llm.made == [(tmp_path, 1)]


@pytest.mark.parametrize("value", ["none", " None "])
def test_app_zero_shot_only_when_asked(fake_llm, monkeypatch, value):
    from aitra.parser import infer

    monkeypatch.setenv(infer.ADAPTER_ENV, value)
    infer.load()
    assert fake_llm.made == [(None, 1)]


def test_app_busy_gpu_raises_a_normal_exception(fake_llm, monkeypatch):
    from aitra.parser import infer, model

    def busy(cap):
        raise SystemExit("GPU BUSY: test")

    monkeypatch.setattr(model, "gpu_guard", busy)
    with pytest.raises(RuntimeError, match="GPU BUSY"):
        infer.parse_split("An lẩu thái", APP_ITEMS)


def _tiny_lora():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from aitra.parser.model import load_config, prepare_for_training

    base = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                        num_attention_heads=2, num_key_value_heads=1, head_dim=8))
    return prepare_for_training(base, load_config()["lora"], kbit=True)


def test_fit_check_frees_each_model_before_the_next_try(monkeypatch):
    """13 Dec: without gc.collect() the OOM of micro 16 stayed on the card during the tries at 8 and 4."""
    import gc
    import weakref

    import bitsandbytes as bnb
    import torch

    from aitra.parser import train
    from aitra.parser.ft_data import Encoded
    from aitra.parser.model import load_config

    refs, alive_at_build, real_step = [], [], train.train_step

    def build(cfg, init_adapter, cpu_smoke=False):
        alive_at_build.append(sum(r() is not None for r in refs))
        m = _tiny_lora()
        refs.append(weakref.ref(m))
        return m

    def step(model, examples, micro, *a):
        out = real_step(model, examples, micro, *a)
        if micro > 4:
            raise torch.OutOfMemoryError("test")
        return out

    monkeypatch.setattr(train, "build", build)
    monkeypatch.setattr(train, "train_step", step)
    monkeypatch.setattr(train, "device", lambda: "cpu")
    monkeypatch.setattr(bnb.optim, "PagedAdamW8bit", torch.optim.AdamW)
    for name in ("reset_peak_memory_stats", "synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: None)
    for name in ("max_memory_reserved", "max_memory_allocated", "memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: 0)
    examples = [Encoded(str(i), [1, 2, 3, 4], [IGNORE, IGNORE, 3, 4]) for i in range(100)]
    gc.collect()
    gc.disable()  # the automatic collector must not hide a leak
    try:
        res = train.fit_check(load_config(), type("Tok", (), {"pad_token_id": 0}), examples, {})
    finally:
        gc.enable()
    assert res["chosen_micro_batch"] == 4
    assert alive_at_build == [0, 0, 0, 0]  # tries 16, 8, 4 and the timing run


def test_oom_retry_runs_after_the_failed_batch_is_freed():
    import weakref

    import torch

    from aitra.parser.infer import _parse_chunk

    held, sizes = [], []

    class Fake:
        def parse_batch(self, pairs):
            sizes.append(len(pairs))
            assert all(r() is None for r in held)  # nothing left from the failed batch
            t = torch.zeros(4)
            held.append(weakref.ref(t))
            if len(pairs) > 2:
                raise torch.OutOfMemoryError("test")
            return list(pairs)

    assert _parse_chunk(Fake(), [0, 1, 2, 3]) == ([0, 1, 2, 3], True)
    assert sizes == [4, 2, 2]
    assert _parse_chunk(Fake(), [5]) == ([5], False)


@pytest.mark.parametrize("from_adapter", [False, True])
def test_build_returns_training_mode_with_checkpointing_active(monkeypatch, tmp_path: Path, from_adapter):
    """13 Dec: from_pretrained returns eval mode, where HF skips gradient checkpointing without an error,
    so the fit check measured memory without it. Checked by behaviour: each MLP runs twice per step."""
    import torch
    from transformers import Qwen3ForCausalLM

    from aitra.parser import model as M
    from aitra.parser import train

    lora = _tiny_lora()
    lora.save_pretrained(tmp_path / "adapter")
    lora.unload().save_pretrained(tmp_path / "base")

    def load_base(cfg, cpu_smoke=False):
        base = Qwen3ForCausalLM.from_pretrained(tmp_path / "base")
        assert not base.training  # the trap
        base.is_loaded_in_4bit = True  # PEFT enables checkpointing only for a k-bit model, as the real one is
        return base

    monkeypatch.setattr(M, "load_base", load_base)
    m = train.build(M.load_config(), tmp_path / "adapter" if from_adapter else None)
    assert all(x.training for x in m.modules())
    calls = []  # a pre-hook: the recomputation may stop early, before a forward hook would run
    m.get_base_model().model.layers[0].mlp.register_forward_pre_hook(lambda *a: calls.append(1))
    ids = torch.tensor([[1, 2, 3, 4]])
    M.target_loss(m, ids, torch.ones_like(ids), torch.tensor([[IGNORE, IGNORE, 3, 4]])).backward()
    assert len(calls) == 2  # forward, then recomputed in backward


# --- 13 Dec, chain b: id list, GPU time budget, checkpoint selection --------------------------

def _id_pair(i: str) -> Pair:
    return Pair(i, [LineItem(name="Bún", quantity=1, amount=0)], "chia đều", truth=None)


def test_pick_ids_keeps_split_order_and_refuses_a_bad_list(tmp_path: Path):
    from aitra.parser.infer import pick_ids

    pairs = [_id_pair(i) for i in "abcd"]
    f = tmp_path / "ids.json"
    f.write_text(json.dumps({"dev": {"ids": ["d", "b"]}, "dev_unseen": {"ids": ["b", "x"]}}), encoding="utf-8")
    assert [p.id for p in pick_ids(pairs, f, "dev")] == ["b", "d"]
    with pytest.raises(SystemExit):  # an unknown id
        pick_ids(pairs, f, "dev_unseen")
    f.write_text(json.dumps({"dev": {"ids": ["b", "b"]}}), encoding="utf-8")
    with pytest.raises(SystemExit):  # a duplicate
        pick_ids(pairs, f, "dev")


def test_budget_stop_counts_only_gpu_time_already_used(tmp_path: Path):
    from aitra.parser.infer import budget_stop

    out = tmp_path / "judge.jsonl"
    assert budget_stop(out, 1.5, now=1000.0) == 1000.0 + 5400
    out.write_text('{"id": "a", "latency_s": 600.0}\n{"id": "b", "latency_s": 400.0}\n', encoding="utf-8")
    assert budget_stop(out, 1.5, now=9000.0) == 9000.0 + 4400


def test_cli_runs_exactly_the_listed_ids_with_the_given_limit(monkeypatch, tmp_path: Path):
    """The default CLI path is unchanged; --ids-file and --max-new-tokens reach the parser and the meta."""
    import aitra.parser.infer as infer
    import aitra.parser.model as model

    seen: list = []

    class Fake:
        def __init__(self, cfg, adapter, batch_size, cpu_smoke=False):
            seen.append(cfg["decode"]["max_new_tokens"])

        def parse_batch(self, pairs):
            seen.append([p.id for p in pairs])
            return [(None, "raw", 0.1)] * len(pairs)

    monkeypatch.setattr(infer, "LLMParser", Fake)
    monkeypatch.setattr(infer, "load_pairs", lambda split: [_id_pair(i) for i in "abcd"])
    monkeypatch.setattr(model, "gpu_guard", lambda cap: {})
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps({"dev": {"ids": ["d", "b"]}}), encoding="utf-8")
    base = ["--system", "llm", "--adapter", "none", "--split", "dev", "--out"]
    infer.main([*base, str(tmp_path / "all.jsonl")])
    infer.main([*base, str(tmp_path / "sub.jsonl"), "--ids-file", str(ids), "--max-new-tokens", "512"])
    assert seen == [192, ["a", "b", "c", "d"], 512, ["b", "d"]]
    meta = json.loads((tmp_path / "sub.meta.json").read_text(encoding="utf-8"))
    assert (meta["n"], meta["done"], meta["max_new_tokens"]) == (2, 2, 512)
    infer.main([*base, str(tmp_path / "none.jsonl"), "--budget-hours", "0"])  # no budget, no batch
    meta = json.loads((tmp_path / "none.meta.json").read_text(encoding="utf-8"))
    assert meta["stopped_early_by_time"] and meta["done"] == 0


@pytest.mark.parametrize(("ep1", "ep2", "want"), [(0.8, 0.7, "ep1"), (0.7, 0.8, "ep2"), (0.8, 0.8, "ep2")])
def test_checkpoint_selection_rule(ep1, ep2, want):
    from aitra.parser.select_ckpt import select

    res = {"component": "parser", "real_test_set": False, "missing_predictions": {"ep1": 0, "ep2": 0},
           "systems": {"ep1": {"exact_match": {"value": ep1}}, "ep2": {"exact_match": {"value": ep2}}}}
    assert select(res) == want
    with pytest.raises(SystemExit):
        select({**res, "missing_predictions": {"ep1": 3, "ep2": 0}})
    with pytest.raises(SystemExit):
        select({**res, "real_test_set": True})


# --- FT-1 report (ft_report.py) ---------------------------------------------------------------

def test_lenient_forgives_format_only():
    from aitra.parser.ft_report import lenient

    raw = ('Đây: {"people": ["A", "B"], "assignments": [{"item": 0, "people": ["A"], "weights": 1, "units": null}], '
           '"default_people": null, "treats": {"payer": "", "covers": null, "items": null}} Giải thích {x}')
    s = lenient(raw, 2)
    assert s.assignments[0].people == ["A"] and s.assignments[0].weights is None and s.treats == []
    assert lenient(raw, 0) is None  # an item out of range stays invalid
    assert lenient(raw[:60], 2) is None and lenient("không có", 2) is None  # cut off, no JSON


def test_join_names_changes_sentence_and_truth_together():
    from aitra.parser.ft_report import join_names, multiword_name

    rec = {"sentence": "Huy Sơn bao Vy", "truth": {"people": ["Huy Sơn", "Vy", "Người 3"], "treats": [{"payer": "Huy Sơn"}]}}
    j = join_names(rec)
    assert j["sentence"] == "HuySơn bao Vy" and j["truth"]["treats"][0]["payer"] == "HuySơn"
    assert j["truth"]["people"][2] == "Người 3" and multiword_name(rec) and not multiword_name(j)


def test_ft2_pool_drops_held_out_templates_and_applies_the_cap():
    from aitra.parser.ft_report import ft2_pool

    rec = lambda t, src="paraphrase": {"template": t, "families": ["tru"], "source": src}  # noqa: E731
    pending = {"a": rec("t1"), "b": rec("t2"), "c": rec("t3"), "d": rec("t4")}
    judged = {k: {"verified": k != "d"} for k in pending}
    out = ft2_pool(pending, judged, {"x": rec("t1", "template")}, {"t2"})
    assert (out["verified"], out["usable"], out["usable_under_cap"], out["train_set_2"]) == (3, 2, 1, 2)


# --- 14 Dec: the Gate 3 input file -------------------------------------------------------------

TSV = "id\titems\tsentence\tlabel\nt001\tPhở bò | Bia x3\tAn phở, Bình bia\tNOT A LABEL\nt002\tTrà đá\tAn bao\t\n"


def test_tsv_inputs_never_read_the_label(tmp_path: Path):
    from aitra.parser.infer import load_tsv_inputs

    f = tmp_path / "s.tsv"
    f.write_text(TSV, encoding="utf-8")
    a, b = load_tsv_inputs(f)
    assert (a.id, a.sentence, [(i.name, i.quantity) for i in a.items]) == ("t001", "An phở, Bình bia", [("Phở bò", 1), ("Bia", 3)])
    assert a.truth is None and b.id == "t002"
    f.write_text(TSV.replace("An bao", " "), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        load_tsv_inputs(f)
    assert "line 3" in str(e.value) and "Trà" not in str(e.value)
    f.write_text(TSV.replace("t002", "t001"), encoding="utf-8")
    with pytest.raises(SystemExit, match="duplicate"):
        load_tsv_inputs(f)


def test_tsv_cli_for_all_systems_and_resume_after_a_cut_line(monkeypatch, tmp_path: Path):
    import aitra.parser.infer as infer
    import aitra.parser.model as model

    seen: list = []

    class Fake:
        def __init__(self, cfg, adapter, batch_size, cpu_smoke=False):
            seen.append((adapter, batch_size, cfg["decode"]["max_new_tokens"]))

        def parse_batch(self, pairs):
            seen.append([p.id for p in pairs])
            return [(None, "raw", 0.1)] * len(pairs)

    monkeypatch.setattr(infer, "LLMParser", Fake)
    monkeypatch.setattr(model, "gpu_guard", lambda cap: {})
    f = tmp_path / "s.tsv"
    f.write_text(TSV, encoding="utf-8")
    for system in ("rules", "rules-v3"):
        out = tmp_path / f"{system}.jsonl"
        infer.main(["--system", system, "--tsv", str(f), "--out", str(out)])
        assert [json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()] == ["t001", "t002"]
    out = tmp_path / "zs.jsonl"
    zs = ["--system", "llm", "--adapter", "none", "--max-new-tokens", "512", "--tsv", str(f), "--out", str(out)]
    infer.main(zs)
    whole = out.read_bytes()
    out.write_bytes(whole[:-5])  # killed while writing the last line
    infer.main(zs)
    assert out.read_bytes() == whole
    assert seen == [(None, 16, 512), ["t001", "t002"], (None, 16, 512), ["t002"]]
    meta = json.loads((tmp_path / "zs.meta.json").read_text(encoding="utf-8"))
    assert (meta["done"], meta["n"], meta["tsv"]) == (2, 2, str(f))
