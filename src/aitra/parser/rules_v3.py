"""``rules-v3`` = the frozen keyword rules (``s3-rules-v2``, rules.py) plus one fix: a name written as
several capitalized words is one person (parser-ft-plan.md, Amendment 2026-12-13f).

v2 reads every capitalized word as its own person, so "Huy Sơn bao" has two people. v3 asks v2 which
words it reads as names, writes each run of adjacent name words as one word ("HuySơn"), lets v2 parse
that sentence, and puts the original spelling back. rules.py is not changed.

Known limit: two people written next to each other with no comma, "và" or "&" ("Phước Nam chia đều")
become one person. v2 would read them as two.
"""

from __future__ import annotations

from collections.abc import Sequence

from aitra.parser import rules
from aitra.parser.rules import ParseError
from aitra.parser.text import _TOKEN_RE, nfc, tokenize
from aitra.schema import LineItem, SplitInstruction

__all__ = ["ParseError", "join_names", "parse_split"]

KEYWORDS = rules.STOPWORDS | {p for ps in rules.PHRASES.values() for p in ps}


def join_names(sentence: str, items: Sequence[str | LineItem]) -> tuple[str, dict[str, str]]:
    """The sentence with each multi-word name written as one word, and {one word: name as written}."""
    text = nfc(sentence)
    toks = tokenize(text)
    spans = [m.span() for m in _TOKEN_RE.finditer(text)]
    names = [it.name if isinstance(it, LineItem) else str(it) for it in items]
    drinks = tuple(i for i, n in enumerate(names) if rules.is_drink(n))
    foods = tuple(i for i in range(len(names)) if i not in drinks)
    kind = {e.pos: e.kind for e in rules._annotate(toks, rules._item_refs(names), drinks, foods)}

    def is_name(i: int) -> bool:
        return kind.get(i) == "name" and toks[i].is_capitalized and toks[i].lower not in rules.SELF_PRONOUNS

    def continues(i: int) -> bool:
        # A capitalized word right after a name belongs to it, also when v2 reads it as something else:
        # a kinship word ("Lan Anh"), or a word that looks like a keyword only without its diacritics
        # ("Cun Cung" against "cùng"). A keyword written as such ("Nam Bao") does not belong.
        if is_name(i):
            return True
        t = toks[i]
        return t.is_capitalized and (t.lower in rules.KIN_PREFIXES and kind.get(i) == "other" or (
            kind.get(i) not in (None, "name", "item", "num") and t.lower not in KEYWORDS))

    out, back, last, i = [], {}, 0, 0
    while i < len(toks):
        j = i + 1
        if is_name(i):
            while j < len(toks) and continues(j) and text[spans[j - 1][1]:spans[j][0]].isspace():
                j += 1
        if j - i > 1:
            joined = "".join(t.text for t in toks[i:j])
            back[joined] = " ".join(t.text for t in toks[i:j])
            out += [text[last:spans[i][0]], joined]
            last = spans[j - 1][1]
        i = j
    return "".join(out) + text[last:], back


def parse_split(sentence: str, items: Sequence[str | LineItem]) -> SplitInstruction:
    """Same contract as ``rules.parse_split``."""
    joined, back = join_names(sentence, items)
    s = rules.parse_split(joined, items)
    if not back:
        return s

    def name(p: str) -> str:
        return back.get(p, p)

    def names(ps: list[str] | None) -> list[str] | None:
        return None if ps is None else [name(p) for p in ps]

    d = s.model_dump()
    d["people"] = names(d["people"])
    d["default_people"] = names(d["default_people"])
    for a in d["assignments"]:
        a["people"] = names(a["people"])
    for t in d["treats"]:
        t["payer"], t["covers"] = name(t["payer"]), names(t["covers"])
    return SplitInstruction(**d)
