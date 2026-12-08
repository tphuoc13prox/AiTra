"""Tests for the relabeling draft script. Synthetic images only; nothing reads the real test set."""

import json
from pathlib import Path

import pytest

from aitra.data.receipts.generate import DEFAULT_MENU_DIR, generate
from aitra.data.receipts.render import usable_fonts
from aitra.data.relabel.__main__ import main as relabel_main
from aitra.data.relabel.drafts import LABEL_FORMAT, guard_paths, make_drafts
from aitra.data.relabel.readers import EmptyReader, SyntheticOracleReader, extract_json, load_reader
from aitra.paths import REAL_DIR
from aitra.schema import Receipt

needs_synth = pytest.mark.skipif(
    not (DEFAULT_MENU_DIR / "dict_translate.json").exists() or not usable_fonts("Đđ"),
    reason="needs Smart Menu files and a Vietnamese font to render synthetic images")


@pytest.fixture(scope="module")
def synth(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("synth")
    generate(out, n=5, seed=42, noise="mixed")
    return out


def test_extract_json():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": {"b": 2}}\n```') == {"a": {"b": 2}}
    assert extract_json('noise { not json } then {"ok": true}') == {"ok": True}
    assert extract_json({"x": 1}) == {"x": 1}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_guard_refuses_real_dir(tmp_path):
    real = tmp_path / "real"
    with pytest.raises(PermissionError):
        guard_paths(real / "images", real_dir=real)
    guard_paths(tmp_path / "relabeled" / "images", real_dir=real)  # fine
    with pytest.raises(PermissionError):  # default: the project's held-out folder (not read: refused first)
        make_drafts(EmptyReader(), REAL_DIR / "images", tmp_path / "drafts")


def test_load_reader_specs(tmp_path):
    assert load_reader("stub-empty").name == "stub-empty"
    assert load_reader("synthetic-oracle", {"labels_dir": str(tmp_path)}).name.startswith("stub-synthetic-oracle")
    assert load_reader("aitra.data.relabel.readers:EmptyReader").name == "stub-empty"
    with pytest.raises(ValueError):
        load_reader("nonsense")


@needs_synth
def test_oracle_drafts_match_labels(synth, tmp_path):
    reader = SyntheticOracleReader(synth / "labels", prose=True)
    m = make_drafts(reader, synth / "images", tmp_path / "drafts")
    assert m["counts"]["valid"] == 5 and "invalid" not in m["counts"]
    assert m["provenance"]["config"]["reader"]["name"] == reader.name
    for label in (synth / "labels").glob("*.json"):
        rec = json.loads((tmp_path / "drafts" / label.name).read_text(encoding="utf-8"))
        assert rec["label_format"] == LABEL_FORMAT and rec["image"] == f"{label.stem}.jpg"
        assert Receipt.model_validate(rec["receipt"]) == Receipt.model_validate_json(label.read_text(encoding="utf-8"))
        side = json.loads((tmp_path / "drafts" / "_raw" / label.name).read_text(encoding="utf-8"))
        assert side["status"] == "valid" and side["arithmetic_warnings"] == []


@needs_synth
def test_failed_and_inconsistent_drafts(synth, tmp_path):
    m = make_drafts(EmptyReader(), synth / "images", tmp_path / "empty")
    assert m["counts"]["invalid"] == 5
    rec = json.loads(next((tmp_path / "empty").glob("syn-*.json")).read_text(encoding="utf-8"))
    assert rec["receipt"] is None and "label from scratch" in rec["notes"]

    class Crashing:
        name, revision = "crash", None

        def read(self, image):
            raise RuntimeError("CUDA out of memory")

    m = make_drafts(Crashing(), synth / "images", tmp_path / "crash", limit=2)
    assert m["counts"] == {"invalid": 2, "with_arithmetic_warnings": 0}

    class WrongTotal(SyntheticOracleReader):
        def read(self, image):
            d = json.loads(super().read(image))
            d["total"] += 1000
            return d

    m = make_drafts(WrongTotal(synth / "labels"), synth / "images", tmp_path / "wrong")
    assert m["counts"]["valid"] == 5 and m["counts"]["with_arithmetic_warnings"] == 5
    rec = json.loads(next((tmp_path / "wrong").glob("syn-*.json")).read_text(encoding="utf-8"))
    assert "Arithmetic warnings" in rec["notes"]


@needs_synth
def test_skip_existing_and_cli(synth, tmp_path, capsys):
    out = tmp_path / "drafts"
    args = ["drafts", "--images", str(synth / "images"), "--out", str(out),
            "--reader", "synthetic-oracle", "--reader-option", f"labels_dir={synth / 'labels'}"]
    assert relabel_main(args) == 0
    assert relabel_main(args) == 0
    assert '"skipped_existing": 5' in capsys.readouterr().out
    assert relabel_main(args + ["--overwrite", "--limit", "2"]) == 0
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["counts"]["valid"] == 2
