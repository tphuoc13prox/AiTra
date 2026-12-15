"""rules-v3: v2 plus multi-word names; and the Gate 3 breakdown by name type."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aitra.parser import rules, rules_v3
from aitra.parser.names_breakdown import has_multiword_name
from aitra.parser.names_breakdown import main as breakdown_main
from aitra.schema import LineItem

ITEMS = [LineItem(name=n, quantity=1, amount=0) for n in ("Phở bò", "Trà đá", "Bia Tiger")]


@pytest.mark.parametrize(("sentence", "people"), [
    ("Huy Sơn phở bò, Tí Tí trà đá, bia chia đều", ["Huy Sơn", "Tí Tí"]),
    ("Lan Anh và Đức An chia đều", ["Lan Anh", "Đức An"]),
    ("Nguyễn Văn An bao hết", ["Nguyễn Văn An"]),
    ("Cun Cung an pho bo, Duy uong tra da", ["Cun Cung", "Duy"]),
    ("HUY  SƠN BAO NƯỚC, NAM PHỞ BÒ", ["HUY SƠN", "NAM"]),
    ("tôi và Huy Sơn chia đều", ["Tôi", "Huy Sơn"]),
])
def test_multiword_name_is_one_person(sentence, people):
    assert rules_v3.parse_split(sentence, ITEMS).people == people


def test_names_go_back_into_every_field():
    s = rules_v3.parse_split("Huy Sơn phở bò, Lan Anh bao Huy Sơn, còn lại Lan Anh", ITEMS)
    assert s.assignments[0].people == ["Huy Sơn"] and s.default_people == ["Lan Anh"]
    assert (s.treats[0].payer, s.treats[0].covers) == ("Lan Anh", ["Huy Sơn"])


@pytest.mark.parametrize("sentence", [
    "Phước phở bò Khôi trà đá, bia chia đều", "anh Nam bao, chị Hoa bia", "phuoc pho bo, nam tra da",
    "Nam Bao Hết", "Phước 2 bia, Nam 1", "3 người chia đều",
])
def test_same_as_v2_without_multiword_names(sentence):
    assert rules_v3.parse_split(sentence, ITEMS) == rules.parse_split(sentence, ITEMS)


def test_multiword_name_definition():
    assert has_multiword_name(["Vy", "Huy  Sơn"]) and has_multiword_name(["Lan Duc"])
    assert not has_multiword_name(["Vy", "Người 2", "Nguoi 3", "Tôi"])


def test_breakdown_counts_and_refuses_real_data_without_the_gate_run(tmp_path: Path):
    gold = tmp_path / "gold.jsonl"
    rows = [{"id": "a", "split": {"people": ["Huy Sơn", "Vy"]}, "quantities": [1]},
            {"id": "b", "split": {"people": ["Nam", "Vy"]}, "quantities": [1]}]
    gold.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    res = {"component": "parser", "real_test_set": False, "gate": None, "manifest": None, "candidate": "ft",
           "systems": {"ft": {}, "rules": {}}, "provenance": {"config": {"B": 50, "seed": 1}},
           "per_unit": {"ids": ["a", "b"], "ft": {"cols": ["exact"], "rows": [[1], [1]]},
                        "rules": {"cols": ["exact"], "rows": [[0], [1]]}}}
    f = tmp_path / "parser.json"
    f.write_text(json.dumps(res), encoding="utf-8")
    args = ["--result", str(f), "--gold", str(gold)]
    out = breakdown_main([*args, "--out", str(tmp_path / "o.json")])
    assert out["groups"]["multi_word_name"]["gains"]["ft - rules"]["value"] == 1.0
    assert out["groups"]["no_multi_word_name"]["n"] == 1
    assert "Sơn" not in (tmp_path / "o.json").read_text(encoding="utf-8")
    log = tmp_path / "looks.csv"
    with pytest.raises(SystemExit, match="real test set"):  # the gold is in the held-out folder
        breakdown_main([*args, "--out", str(tmp_path / "p.json")], look_log=log, real_dir=tmp_path)
    assert not log.exists()
