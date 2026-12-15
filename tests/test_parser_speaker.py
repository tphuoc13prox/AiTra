"""The speaker output step and the two code-made dev sets (parser-ft-plan.md, Amendment 2026-12-14b)."""

import json
import unicodedata

import pytest

from aitra.data.splits.probe_sets import make_shared, make_speaker, speaker_options
from aitra.eval.metrics import score_split
from aitra.parser.infer import decode_output
from aitra.parser.prompt import target_json
from aitra.parser.speaker import write_speaker
from aitra.schema import SplitInstruction as SI


@pytest.mark.parametrize("word", ["tui", "Tui", "MÌNH", "mình", "tôi", "TÔI", unicodedata.normalize("NFD", "Mình")])
def test_speaker_word_becomes_toi_everywhere(word):
    s = write_speaker(SI(people=[word, "Nam"], assignments=[{"item": 0, "people": [word]}], default_people=["Nam", word],
                         treats=[{"payer": word, "covers": [word, "Nam"]}]))
    assert s.people == ["Tôi", "Nam"] and s.assignments[0].people == ["Tôi"] and s.default_people == ["Nam", "Tôi"]
    assert s.treats[0].payer == "Tôi" and s.treats[0].covers == ["Tôi", "Nam"]


@pytest.mark.parametrize("name", ["Minh", "minh", "toi", "Tớ", "tụi mình", "Mình Anh", "Người 1", "Tôi"])
def test_other_names_are_left_alone(name):
    s = SI(people=[name, "Nam"])
    assert write_speaker(s) is s


def test_merge_only_what_the_step_makes_collide():
    s = write_speaker(SI(people=["Tui", "mình", "Nam"], assignments=[
        {"item": 0, "people": ["Tui", "Nam", "mình"], "weights": [2, 1, 1]},
        {"item": 1, "people": ["mình", "Tui"], "units": [1, 1]}, {"item": 2, "people": ["Tui", "mình", "Nam"]}]))
    assert s.people == ["Tôi", "Nam"]
    assert (s.assignments[0].people, s.assignments[0].weights) == (["Tôi", "Nam"], [3, 1])
    assert (s.assignments[1].people, s.assignments[1].units) == (["Tôi"], [2])
    assert s.assignments[2].people == ["Tôi", "Nam"] and s.assignments[2].weights is None  # one person, one share
    same = SI(people=["Nam", "Nam", "Tôi", "Tôi"])  # the model's own duplicates, nothing to map
    assert write_speaker(same) is same
    assert write_speaker(SI(people=["Nam", "Nam", "tui"])).people == ["Nam", "Nam", "Tôi"]


def test_decode_output_applies_the_step_and_never_rescues_an_invalid_output():
    assert decode_output('{"people":["Tui","Nam"]}', 1).people == ["Tôi", "Nam"]
    assert decode_output('{"people":["Tui"],"assignments":[{"item":0,"people":["tui"]}]}', 1) is None
    assert decode_output("no json", 1) is None


def _rec(sentence, people, assignments=(), items=("Phở", "Bia", "Trà"), surface=(), **kw):
    truth = {"people": people, "assignments": [{"item": i, "people": p, "weights": None, "units": None} for i, p in assignments],
             "default_people": None, "treats": []}
    return {"id": "x", "split": "dev", "items": list(items), "quantities": [1.0] * len(items), "sentence": sentence,
            "truth": truth | kw, "surface": list(surface)}


def test_speaker_pair_changes_the_name_only():
    (r,), _ = make_speaker([_rec("Nam ăn phở, Hoa có bia", ["Nam", "Hoa"], [(0, ["Nam"]), (1, ["Hoa"])])])
    assert "Tôi" in r["truth"]["people"] and r["person"] not in r["truth"]["people"] and r["person"] not in r["sentence"]
    assert r["sentence"].lower().replace(r["variant"], r["person"].lower()) == "nam ăn phở, hoa có bia"
    assert r["sentence"][0].isupper()


@pytest.mark.parametrize("sentence,people,person,reason", [
    ("Nam Hoa Vy cùng đi ăn", ["Nam", "Hoa", "Vy"], "Hoa", "no separator"),
    ("Hoa trả Nam kia", ["Nam", "Hoa"], "Nam", "pointing"),
    ("bọn Nam và Hoa chia đều", ["Nam", "Hoa"], "Nam", "group word"),
    ("Hoa bao Nam's share", ["Nam", "Hoa"], "Nam", "possessive"),
    ("Huy ăn phở, Huy Sơn ăn bia", ["Huy", "Huy Sơn"], "Huy", "part of another name"),
    ("Phở chia cho 2 người", ["Người 1", "Người 2"], "Người 1", "anonymous"),
    ("Bia ăn phở", ["Bia"], "Bia", "word of an item"),
])
def test_speaker_skip_rules(sentence, people, person, reason):
    options, why = speaker_options(_rec(sentence, people), person)
    assert options == [] and reason in why


def test_minh_is_not_used_where_it_reads_as_oneself():
    assert speaker_options(_rec("Nam ăn phở một mình", ["Nam"]), "Nam")[0] == ["tui", "tôi"]
    assert speaker_options(_rec("Hoa bao Nam", ["Nam", "Hoa"]), "Nam")[0] == ["tui", "tôi"]
    assert speaker_options(_rec("Nam an pho", ["Nam"], surface=["no_diacritics"]), "Nam")[0] == ["tui"]


def test_shared_versions_keep_the_meaning():
    rec = _rec("Nam ăn phở, Hoa có bia, còn lại thì chia đều cho 3 người", ["Nam", "Hoa", "Người 3"],
               [(0, ["Nam"]), (1, ["Hoa"])])
    out, _ = make_shared([rec])
    by = {r["variant"]: r for r in out}
    assert by["control"]["sentence"] == rec["sentence"]
    assert by["named"]["sentence"] == "Nam ăn phở, Hoa có bia, trà thì chia đều cho 3 người"
    assert by["bare"]["sentence"] == "Nam phở, Hoa bia, trà thì chia đều"
    assert by["named"]["truth"] == rec["truth"] and by["bare"]["truth"]["people"] == ["Nam", "Hoa"]


def test_shared_trims_unmentioned_items_and_renumbers():
    rec = _rec("Nam ăn kem, Hoa có bia – cái khác chia đều", ["Nam", "Hoa"], [(5, ["Nam"]), (1, ["Hoa"])],
               items=("Phở", "Bia", "Trà", "Chè", "Xôi", "Kem"), treats=[{"payer": "Nam", "covers": None, "items": [3]}])
    out, _ = make_shared([rec])
    for r in out:
        own = {r["items"][a["item"]]: a["people"] for a in r["truth"]["assignments"]}
        assert own == {"Kem": ["Nam"], "Bia": ["Hoa"]} and len(r["items"]) in (4, 5)
        assert [r["items"][i] for i in r["truth"]["treats"][0]["items"]] == ["Chè"]
        assert len(r["quantities"]) == len(r["items"])
    assert make_shared([_rec("Nam ăn phở, còn lại thì chia đều", ["Nam"], [(0, ["Nam"])])])[0] == []


def test_probe_report(tmp_path):
    from aitra.parser import probe_report

    recs, _ = make_speaker([_rec("Nam ăn phở, Hoa có bia", ["Nam", "Hoa"], [(0, ["Nam"]), (1, ["Hoa"])]) | {"id": i} for i in "ab"])
    (tmp_path / "speaker.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    good = target_json(SI.model_validate(recs[0]["truth"])).replace("Tôi", "Tui")  # right, but the speaker is copied
    raws = [good, json.dumps({"people": [p for p in recs[1]["truth"]["people"] if p != "Tôi"]})]
    pred = tmp_path / "p.jsonl"
    pred.write_text("".join(json.dumps({"id": r["id"], "split": None, "raw": x}) + "\n" for r, x in zip(recs, raws)), encoding="utf-8")
    out = probe_report.main(["--pred", f"speaker={pred}", "--probes", str(tmp_path), "--out", str(tmp_path / "o.json")])["speaker"]
    assert out["exact_match"]["all"]["value"] == 0.5 and out["without_output_step"]["all"]["value"] == 0.0
    assert out["errors"]["dev"] == {"speaker missing, nobody new": 1} and out["wrong_ids"] == [recs[1]["id"]]
    s = SI.model_validate(recs[0]["truth"])
    assert score_split(decode_output(good, 3), s, [1, 1, 1])["exact"] == 1
