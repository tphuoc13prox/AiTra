"""Seed generation by Qwen3-4B (Amendment 2026-12-09), tested with a fake model on CPU.

Fixture patterns, names and dishes here are test-only and never read by the generator.
"""

import json
import re

from aitra.data.splits import seedgen as sg
from aitra.data.splits.seeds import KNOWN_SLOTS, SLOT_RE, load_names, load_seeds
from aitra.parser.prompt import target_json
from aitra.parser.rules import parse_split
from aitra.parser.text import has_diacritics
from aitra.schema import LineItem

FIXTURE_LINES = {
    "deu": ["{NGUOI} chia đều nha", "chia deu {N} nguoi"],
    "rieng": ["{A} {MON_A}, còn lại chia đều"],
    "con_lai": ["{A} {MON_A}, còn lại {B} với {C}"],
    "sl": ["{A} {SL_A} {MON}, {B} {SL_B}"],
    "sl_le": ["{A} {SL_A} {MON}, còn lại chia đều"],
    "nhom": ["{A} với {B} chung {MON}, {NGUOI} chia đều"],
    "bao": ["{A} bao hết"],
    "bao_mon": ["{A} bao {MON}"],
    "bao_nuoc": ["{A} bao nước"],
    "tra_phan": ["{A} trả phần {B}"],
    "tru": ["{MON} chia {NGUOI} trừ {A}"],
}
FIXTURE_NAMES = ["Phước", "Khôi", "Nam", "Lan", "Huy", "Vy", "Tú", "Bia", "Anh Tuấn", "Hai"]
RECEIPTS = [
    [("PHỞ BÒ", 2.0), ("CƠM TẤM", 1.0), ("TRÀ ĐÁ", 3.0), ("BIA SÀI GÒN", 6.0), ("GỎI CUỐN", 4.0)],
    [("BÚN CHẢ", 3.0), ("NEM RÁN", 2.0), ("NƯỚC CAM", 2.0), ("BIA TIGER", 5.0), ("MÌ XÀO", 1.0)],
]


class FakeModel:
    """Sampled requests get fixture text; greedy round-trips are answered by the keyword rules."""

    def __init__(self):
        self.calls = 0

    def chat(self, convs, *, max_new_tokens, sample, seed=None):
        self.calls += 1
        return [self._one(c, sample) for c in convs]

    def _one(self, conv, sample):
        user = conv[-1]["content"]
        if not sample:
            body = user.split("Câu:\n", 1)
            lines = body[0].splitlines()[1:]
            items = []
            for line in lines:
                name = line.split(". ", 1)[1]
                m = re.search(r" x(\d+)$", name)
                items.append(LineItem(name=name[: m.start()] if m else name, quantity=float(m.group(1)) if m else 1, amount=0))
            try:
                return target_json(parse_split(body[1], items))
            except ValueError:
                return "no"
        if "List 15 different" in user:
            return "\n".join(f"{i + 1}. {n}" for i, n in enumerate(FIXTURE_NAMES))
        if "join two names" in user:
            return "- với\n- và\n- +\n- cùng với (with)"
        fam = next(f for f, m in sg.FAMILY_MEANING.items() if m in user)
        return "\n".join(f"{i + 1}. {line}" for i, line in enumerate(FIXTURE_LINES[fam]))


def test_prompts_have_no_vietnamese_and_only_known_slots():
    for name, text in sg.prompt_texts().items():
        assert not any(has_diacritics(w) for w in re.findall(r"\w+", text)), name
        assert set(SLOT_RE.findall(text)) <= KNOWN_SLOTS | {"MON_X", "SL_X"}, name


def test_requests_are_deterministic_and_seeded_by_index():
    cells = sg.cell_requests()
    assert len(cells) == 55 and len({r.key for r in cells}) == 55
    assert [r.index for r in cells] == list(range(55))
    assert sg.joiner_request().seed == sg.SEED + 55
    assert [r.seed for r in sg.name_requests(1)] == [sg.SEED + 1056 + i for i in range(5)]


def test_parse_lines():
    assert sg.parse_pattern_lines("1. {A} x\n- {B} y\n\n  sl\t{A} {SL_A}  \n\"{C} z\"") == ["{A} x", "{B} y", "{A} {SL_A}", "{C} z"]
    assert sg.parse_name_lines("1. Nam - tên nam\n2) Lan (nữ)\n- Vy") == ["Nam", "Lan", "Vy"]
    assert sg.parse_joiner_lines("1. và\n- với (with)\n- +\n- và\n- một câu dài quá mức cho phép") == ["và", "với", "+"]


def test_name_verdict():
    first = {"phở", "bia"}
    assert sg.name_verdict("Phước", set(), first) == "ok"
    assert sg.name_verdict("Hai", set(), first) == "ok"  # number words are allowed (birth order)
    assert sg.name_verdict("Minh", set(), first) == "ok"  # NAME_LIKE
    assert sg.name_verdict("Bia", set(), first).startswith(("keyword:", "item:"))
    assert sg.name_verdict("Pho", set(), first) == "item:phở"  # no diacritics: compared folded
    assert sg.name_verdict("Anh Tuấn", set(), first) == "keyword:anh"
    assert sg.name_verdict("Nguyễn Văn An", set(), first) == "words"
    assert sg.name_verdict("Vy2", set(), first) == "letters"
    assert sg.name_verdict("vy", {"vy"}, first) == "duplicate"
    assert sg.normalize_name("bé ba") == "Bé Ba"


def test_candidates_validate_and_dedupe():
    outputs = {r.key: "" for r in sg.cell_requests()}
    outputs["deu/a"] = "{NGUOI} chia đều nha\n{NGUOI} chia deu nha\n{A} {MON_A}\nkhông có slot\n{A} {B} {C} {D} chia đều hết bữa nha\n{A} {B} {C} chia đều hết bữa nha"
    outputs["rieng/a"] = "{NGUOI} chia đều nha"
    cands = sg.candidates_from(outputs)
    st = {c["id"]: c["status"] for c in cands}
    assert st["c00-0"] is None
    assert st["c00-1"] == "duplicate"  # same text after folding
    assert st["c00-2"] == "invalid"
    assert st["c00-3"] == "no_pattern"
    assert "c00-4" not in st  # only the first PER_CELL lines of a cell
    assert st["c05-0"] == "invalid"  # rieng needs {MON_X}
    assert sg.jaccard("{A} {B} {C} chia đều hết bữa nha", "{A} {B} {C} {D} chia đều hết bữa nha") >= 0.8


def test_select_quota_and_styles():
    survivors = [{"id": f"{f}-{s}-{i}", "family": f, "style": s} for f in sg.FAMILY_ORDER for s in sg.STYLES for i in range(2)]
    sel = sg.select(survivors)
    by_fam = {f: [c for c in sel if c["family"] == f] for f in sg.FAMILY_ORDER}
    assert all(len(v) == sg.QUOTA[f] for f, v in by_fam.items())
    assert len(sel) == 40
    assert all(len({c["style"] for c in v}) == len(v) for v in by_fam.values())  # no style twice while others remain
    assert sg.select(survivors) == sel
    few = [c for c in survivors if c["family"] != "bao" or c["style"] == "a"]
    assert len([c for c in sg.select(few) if c["family"] == "bao"]) == 2  # shortfall: no top-up


def test_run_end_to_end_with_fake_model(tmp_path):
    model = FakeModel()
    summary_path = tmp_path / "summary.json"
    m = sg.run(tmp_path / "seeds", RECEIPTS, lambda: model, summary_path, batch_size=8)
    patterns, joiners = load_seeds(tmp_path / "seeds" / "seed_patterns.tsv")
    names = load_names(tmp_path / "seeds" / "names.txt")
    assert "Bia" not in names and "Anh Tuấn" not in names and "Phước" in names
    assert set(joiners) <= {"với", "và", "+", "cùng với"} and joiners
    assert len(patterns) == m["selected"] > 0
    assert len(m["dev_unseen_ids"]) <= 4
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    text = json.dumps(summary, ensure_ascii=False)
    assert "chia" not in text and "Phước" not in text  # counts only, no wording or names
    assert summary["names"]["rounds"] == 3  # 8 ok names per round < 50
    # Resume: nothing is asked again.
    calls = model.calls
    sg.run(tmp_path / "seeds", RECEIPTS, lambda: model, None, batch_size=8)
    assert model.calls == calls


def test_names_20261210_rules():
    kept, log = sg.filter_names_20261210(["Cún", "Cún Cưng", "Cậu", "Minh", "Lò Lò", "Lô", "Tí", "Tý", "Ty"])
    assert kept == ["Cún Cưng", "Minh", "Lò Lò", "Tí", "Tý"]
    verdicts = {r["name"]: r["verdict"].split(":")[0] for r in log}
    assert verdicts == {"Cậu": "pronoun", "Cún": "part_of", "Lô": "part_of", "Ty": "same_folded"}


def test_joiners_between_names():
    lines = ["{A} và {B} chia {MON}", "{MON} + {MON_B}", "{A} & {MON}"]
    assert sg.joiners_between_names(["và", "+", "&", "với"], lines) == ["và"]


def test_select_skips_rejects_without_moving_other_draws():
    surv = [{"id": f"{f}-{s}-{k}", "family": f, "style": s} for f in sg.FAMILY_ORDER for s in sg.STYLES for k in range(2)]
    base = sg.select(surv)
    assert len(base) == 40
    rej = base[0]["id"]
    again = sg.select(surv, rejects=frozenset({rej}))
    assert rej not in {c["id"] for c in again} and len(again) == 40
    changed = [(a["id"], b["id"]) for a, b in zip(base, again) if a["id"] != b["id"]]
    assert len(changed) == 1 and changed[0][1].rsplit("-", 1)[0] == rej.rsplit("-", 1)[0]  # same cell


def test_nhom_negated_clause():
    assert sg.nhom_negated("{MON} chỉ cho {A} và {B}, còn {C} và {D} không tham gia")
    assert sg.nhom_negated("{A} {B} chia {MON} trừ {C}")
    assert not sg.nhom_negated("{A} và {B} chia {MON}, {C} ăn {MON_C}")


def test_redraw_keeps_reviewed_lines_in_place():
    surv = [{"id": f"c{i:02d}-{j}", "cell": sg.cell_requests()[i].key, "family": sg.cell_requests()[i].key.split("/")[0]}
            for i in range(55) for j in range(3)]
    reviewed = ["c00-0", "c05-1", "c06-2"]
    out, log = sg.redraw(surv, reviewed, frozenset({"c05-1"}))
    assert [c["id"] for c in out][0::2] == ["c00-0", "c06-2"]
    assert out[1]["cell"] == surv[16]["cell"] and out[1]["id"] != "c05-1" and log[0]["how"] == "same_cell"


def test_item_kind_and_drink_safe():
    from aitra.data.splits.sample import drink_safe, item_kind
    assert item_kind("Pepsi Coca") == "drink" and item_kind("Cá hường chiên") == "food"
    assert item_kind("HEINEKIN") is None and item_kind("Mực chiên nước mắm") is None
    assert drink_safe(["Pepsi", "Cơm gà"]) and not drink_safe(["Pepsi", "HEINEKIN"]) and not drink_safe(["Cơm gà"])


def test_round2_validator_rules():
    r = sg.rule_violation
    assert r("con_lai", "{A} và {B} đã ăn {MON_A} và {MON_B} riêng nên chỉ {C} và {D} chia phần còn lại")
    assert r("con_lai", "{A} có {MON_A}, còn lại {C} & {D} chia cho {MON}")
    assert r("sl", "{A} ăn {SL_A} phần {MON}, {B} ăn {SL_B}, phần này chia đều {N} người")
    assert r("sl", "{A} có {SL_A}, {B} có {SL_B} — {N} người chia {MON} đều")
    assert r("nhom", "{A}, {B} drink {MON} together, {C}, {D} and {NGUOI} split the rest equally.")
    assert r("nhom", "{A} and {B} split {MON} (no one else), {C}, {D}, {NGUOI} pay for everything else.")
    assert r("deu", "{NGUOI} uống {MON} chia đều")
    assert r("rieng", "{A} có {MON_A}, {B} có {MON_B}, còn lại thì chia đều cho {N} người.") is None
    assert r("nhom", "{A} và {B} chia {MON}, còn lại {NGUOI} chia đều") is None
    assert r("bao_nuoc", "{A} bao nước {MON}") is None
