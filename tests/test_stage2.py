"""Stage-2 runner plumbing with a fake model (CPU). Fixtures are test-only."""

import json

from aitra.data.splits import stage2
from test_seedgen import RECEIPTS, FakeModel

SEEDS = """#joiners: với | và
deu\t{NGUOI} chia đều nha
rieng\t{A} {MON_A}, còn lại chia đều
sl\t{A} {SL_A} {MON}, {B} {SL_B}
tru\t{MON} chia {NGUOI} trừ {A}
bao\t{A} bao hết
"""


class ParaModel(FakeModel):
    def _one(self, conv, sample):
        if sample:
            s = conv[-1]["content"]
            return f'"{s} nha"' if self.calls % 2 else s.lower()
        return super()._one(conv, sample)


def test_stage2_end_to_end(tmp_path):
    seeds = tmp_path / "seeds"
    seeds.mkdir()
    (seeds / "seed_patterns.tsv").write_text(SEEDS, encoding="utf-8")
    (seeds / "names.txt").write_text("Phước\nKhôi\nNam\nLan\nHuy\nVy\n", encoding="utf-8")
    model = ParaModel()
    out = tmp_path / "v1"
    s = stage2.run(seeds, RECEIPTS * 3, out, 40, lambda: model, ["s05"], tmp_path / "summary.json", batch_size=8)
    assert s["templates"] == 40 and s["paraphrase_candidates"] == 80
    assert set(s["paraphrase_verdicts"]) <= {"rules", "roundtrip", "reject"}
    unseen = [json.loads(x) for x in (out / "pairs_dev_unseen.jsonl").read_text(encoding="utf-8").splitlines()]
    train = [json.loads(x) for x in (out / "pairs_train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("s05" in r["seed_ids"] for r in unseen)
    assert not any("s05" in r["seed_ids"] for r in train)
    assert sum(r["source"] == "template" for r in train) <= max(1, len(train) // 4)
    assert "chia" not in (tmp_path / "summary.json").read_text(encoding="utf-8")
    calls = model.calls
    stage2.run(seeds, RECEIPTS * 3, out, 40, lambda: model, ["s05"], None, batch_size=8)
    assert model.calls == calls  # resumed from the caches


def test_clean_paraphrase():
    assert stage2.clean_paraphrase('\n  "Nam bao hết nha"\nGiải thích') == "Nam bao hết nha"
    assert stage2.clean_paraphrase("") == ""
