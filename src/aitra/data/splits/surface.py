"""Label-preserving surface transforms of template fills (Amendment 2026-12-10, full-run note).

Cheap variety without a model and without new words: every transform only re-spells what the
sentence already says, using spellings the keyword rules already know. Rates are fixed here and
the draws use ``Random("1209-surface")`` in template order; the summary records what was applied.

- ``no_diacritics``: strip diacritics from the whole sentence (names too; the truth's names are
  re-spelled the same way, so they still match the sentence). Skipped if two names would collide.
- ``no_final_punct``: drop a final . ! ? or ,
- ``lower_first``: lowercase the first letter when the sentence does not start with a name.
- ``nha_nhe``: swap the particles "nha" and "nhé" (both in the rules' vocabulary).
- ``joiner_swap``: swap the kept joiners "và" and "&".

Chat abbreviations such as ko/k, đc, vs are not in the rules' vocabulary, so they are not used.
A transformed fill is kept only if it still passes ``check_invariants``; otherwise the original
sentence stays.
"""

from __future__ import annotations

import random
import re
import unicodedata

from aitra.data.splits.sample import Example
from aitra.data.splits.verify import check_invariants
from aitra.schema import SplitInstruction

RATES = {"no_diacritics": 0.25, "no_final_punct": 0.3, "lower_first": 0.3, "nha_nhe": 0.5, "joiner_swap": 0.2}


def strip_diacritics(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")


def _rename(truth: SplitInstruction, mapping: dict[str, str]) -> SplitInstruction:
    d = truth.model_dump()
    m = lambda n: mapping.get(n, n)  # noqa: E731
    d["people"] = [m(p) for p in d["people"]]
    for a in d["assignments"]:
        a["people"] = [m(p) for p in a["people"]]
    if d.get("default_people") is not None:
        d["default_people"] = [m(p) for p in d["default_people"]]
    for t in d["treats"]:
        t["payer"] = m(t["payer"])
        if t.get("covers") is not None:
            t["covers"] = [m(p) for p in t["covers"]]
    return SplitInstruction.model_validate(d)


def _swap(text: str, a: str, b: str) -> str:
    rx = re.compile(r"(?<!\w)(" + re.escape(a) + "|" + re.escape(b) + r")(?!\w)")
    return rx.sub(lambda mt: b if mt.group(1) == a else a, text)


def transform(rng: random.Random, ex: Example) -> tuple[str, SplitInstruction, list[str]]:
    """(sentence, truth, applied transforms). Draws every rate in a fixed order, so runs repeat."""
    draws = {k: rng.random() < r for k, r in RATES.items()}
    sentence, truth, applied = ex.sentence, ex.truth, []
    named = [p for p in truth.people if not p.startswith("Người ")]
    if draws["no_diacritics"]:
        mapping = {p: strip_diacritics(p) for p in named}
        if len(set(mapping.values())) == len(mapping):
            sentence, truth = strip_diacritics(sentence), _rename(truth, mapping)
            applied.append("no_diacritics")
    if draws["nha_nhe"] and re.search(r"(?<!\w)(nha|nhé|nhe)(?!\w)", sentence):
        sentence = _swap(sentence, "nha", "nhé" if "no_diacritics" not in applied else "nhe")
        applied.append("nha_nhe")
    if draws["joiner_swap"] and re.search(r"(?<!\w)(và|va)(?!\w)|&", sentence):
        sentence = _swap(sentence, "và" if "no_diacritics" not in applied else "va", "&")
        applied.append("joiner_swap")
    if draws["no_final_punct"] and sentence.rstrip()[-1:] in ".!?,":
        sentence = sentence.rstrip()[:-1].rstrip()
        applied.append("no_final_punct")
    if draws["lower_first"] and sentence[:1].isupper():
        names_now = [p for p in truth.people if not p.startswith("Người ")]
        if not any(sentence.startswith(p) for p in names_now):
            sentence = sentence[:1].lower() + sentence[1:]
            applied.append("lower_first")
    if not applied:
        return ex.sentence, ex.truth, []
    # checked against the original fill (its names, digits, items, family markers), truth re-spelled
    ref = Example(items=ex.items, quantities=ex.quantities, sentence=ex.sentence, truth=truth, seed_ids=ex.seed_ids,
                  families=ex.families, mentions=ex.mentions, numbers=ex.numbers)
    if not check_invariants(sentence, ref).ok:
        return ex.sentence, ex.truth, ["rejected:" + "+".join(applied)]
    return sentence, truth, applied
