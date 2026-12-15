"""Base models are found in either cache and never downloaded. CPU only: no weights are loaded."""

import json

import pytest

from aitra import hf_cache
from aitra.app.interfaces import engines_from_env
from aitra.app.models import Engine
from aitra.hf_cache import BaseModelNotFound, cached, find_snapshot

REV = "a" * 40


@pytest.fixture
def caches(tmp_path, monkeypatch):
    """Two empty caches standing in for D: and C:."""
    d, c = tmp_path / "d", tmp_path / "c"
    monkeypatch.setattr(hf_cache, "cache_dirs", lambda: [d, c])
    return d, c


def put(cache, model_id, files=("config.json", "tokenizer.json", "model.safetensors"), revision=REV):
    snap = cache / f"models--{model_id.replace('/', '--')}" / "snapshots" / revision
    snap.mkdir(parents=True)
    for f in files:
        (snap / f).write_text("{}", encoding="utf-8")
    return snap


def test_each_model_is_found_in_its_own_cache(caches):
    d, c = caches
    put(d, "Qwen/parser")
    put(c, "Qwen/reader")
    assert cached("Qwen/parser", REV) == {"cache_dir": str(d), "local_files_only": True}
    assert cached("Qwen/reader", REV) == {"cache_dir": str(c), "local_files_only": True}


def test_missing_model_names_both_paths(caches):
    with pytest.raises(BaseModelNotFound) as e:
        find_snapshot("Qwen/x", REV)
    assert all(str(p) in str(e.value) for p in caches) and "nothing downloaded" in str(e.value)


def test_other_revision_and_interrupted_download_do_not_count(caches):
    d, c = caches
    put(d, "Qwen/x", revision="b" * 40)
    snap = put(c, "Qwen/x", files=("config.json", "tokenizer.json", "part-1.safetensors"))
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "part-1.safetensors", "b": "part-2.safetensors"}}), encoding="utf-8")
    with pytest.raises(BaseModelNotFound, match="incomplete: no part-2.safetensors"):
        find_snapshot("Qwen/x", REV)
    (snap / "part-2.safetensors").write_text("", encoding="utf-8")
    assert find_snapshot("Qwen/x", REV) == (c, snap)


def test_search_order(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    dirs = hf_cache.cache_dirs()
    assert dirs[0] == tmp_path / "hub" and len(dirs) == 3
    assert dirs[1].as_posix().endswith("/hf/hub") and dirs[2].as_posix().endswith(".cache/huggingface/hub")


def test_local_folder_is_used_as_is(tmp_path):
    assert cached(str(tmp_path), "main") == {}


def test_loaders_pass_the_cache_and_never_download(caches, monkeypatch):
    """The real load functions of S1 and S3, with transformers' from_pretrained replaced."""
    import transformers

    from aitra.parser import model as parser_model
    from aitra.reader import model as reader_model

    d, c = caches
    cfg = parser_model.load_config()
    put(d, cfg["model_id"], revision=cfg["revision"])
    put(c, reader_model.MODEL_ID, revision=reader_model.REVISION)
    calls = []

    def record(name):
        def from_pretrained(model_id, **kw):
            calls.append((name, model_id, kw["revision"], kw["cache_dir"], kw["local_files_only"]))
            return type("Fake", (), {"pad_token": "x"})()
        return from_pretrained

    for name in ("AutoProcessor", "Qwen2VLForConditionalGeneration", "AutoTokenizer", "AutoModelForCausalLM"):
        monkeypatch.setattr(getattr(transformers, name), "from_pretrained", record(name))
    reader_model.load_processor(768)
    reader_model.load_base()
    parser_model.load_tokenizer(cfg)
    parser_model.load_base(cfg)
    reader = (reader_model.MODEL_ID, reader_model.REVISION, str(c), True)
    parser = (cfg["model_id"], cfg["revision"], str(d), True)
    assert calls == [("AutoProcessor", *reader), ("Qwen2VLForConditionalGeneration", *reader),
                     ("AutoTokenizer", *parser), ("AutoModelForCausalLM", *parser)]


@pytest.mark.parametrize("home", ["D:/AiTraData/hf", "nowhere"])
def test_real_processor_and_tokenizer_load_whatever_hf_home_is(home, monkeypatch, tmp_path):
    """On the laptop: the actual caches, tokenizer and processor files only."""
    from aitra.parser.model import load_config, load_tokenizer
    from aitra.reader.model import load_processor

    monkeypatch.setenv("HF_HOME", str(tmp_path) if home == "nowhere" else home)
    try:
        processor, tok = load_processor(768), load_tokenizer(load_config())
    except BaseModelNotFound as e:
        pytest.skip(str(e))
    assert processor.tokenizer("phở").input_ids and tok("phở").input_ids


def test_engine_reports_its_base_before_loading(caches, monkeypatch):
    d, _ = caches
    monkeypatch.setenv("AITRA_READER", "vlm,ocr")
    monkeypatch.setenv("AITRA_PARSER", "llm")
    engines = engines_from_env()
    with pytest.raises(BaseModelNotFound):
        engines.find_bases()
    for e in (engines.readers[0], engines.parsers[0]):
        put(d, e.base["model_id"], revision=e.base["revision"])
    assert [(n, p.name) for n, p in engines.find_bases()] == [
        ("vlm", engines.readers[0].base["revision"]), ("llm", engines.parsers[0].base["revision"])]
    assert not engines.readers[0].loaded and Engine("ocr", spec="aitra.app.engines:ocr_regex_reader").base is None
