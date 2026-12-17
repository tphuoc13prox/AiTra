"""``rules-v3`` = the frozen keyword rules (``s3-rules-v2``, rules.py) plus one fix: a name written as
several capitalized words is one person (parser-ft-plan.md, Amendment 2026-12-13f).

v2 reads every capitalized word as its own person, so "Huy Sơn bao" has two people. v3 asks v2 which
words it reads as names, writes each run of adjacent name words as one word ("HuySơn"), lets v2 parse
that sentence, and puts the original spelling back. rules.py is not changed.

Known limit: two people written next to each other with no comma, "và" or "&" ("Phước Nam chia đều")
become one person. v2 would read them as two.

Second fix (16 Dec, after Gate 3 was scored on 65e4382 and the end-to-end run on b567057, which keep
their numbers): v2 cuts clauses at every comma, so in "Phước uống nước ngọt, còn lại Phước, Khôi chia
đều" the rest went to Phước alone and Khôi was a clause of his own that said nothing. After "còn lại", a
comma between a name and a part that holds only names (and words such as "chia đều") now lists people of
the same clause: v3 writes it as "và" before v2 parses. A part with an item, a number, "bao"/"trả",
"trừ" or another "còn lại" is still a clause of its own ("còn lại Nam, Khôi trà đá").
"""

from __future__ import annotations

from collections.abc import Sequence

from aitra.parser import rules
from aitra.parser.rules import ParseError
from aitra.parser.text import _TOKEN_RE, nfc, tokenize
from aitra.schema import LineItem, SplitInstruction

__all__ = ["ParseError", "join_names", "join_rest_lists", "parse_split"]

KEYWORDS = rules.STOPWORDS | {p for ps in rules.PHRASES.values() for p in ps}
CLAUSE_BREAKS = {",", ";", ".", "!", "?"}  # as in rules._split_clauses
OWN_CLAUSE = {"item", "num", "treat", "exclude", "rest"}


def _annotate(text: str, items: Sequence[str | LineItem]):
    toks = tokenize(text)
    spans = [m.span() for m in _TOKEN_RE.finditer(text)]
    names = [it.name if isinstance(it, LineItem) else str(it) for it in items]
    drinks = tuple(i for i, n in enumerate(names) if rules.is_drink(n))
    foods = tuple(i for i in range(len(names)) if i not in drinks)
    return toks, spans, rules._annotate(toks, rules._item_refs(names), drinks, foods)


def join_rest_lists(sentence: str, items: Sequence[str | LineItem]) -> str:
    """"còn lại Phước, Khôi chia đều" -> "còn lại Phước và Khôi chia đều" (see the module docstring)."""
    text = nfc(sentence)
    _, spans, elems = _annotate(text, items)

    def names_only(j: int) -> bool:
        part = []
        for e in elems[j:]:
            if e.kind == "rest" or e.kind == "punct" and e.text in CLAUSE_BREAKS:
                break
            part.append(e)
        return bool(part) and part[0].kind == "name" and not any(e.kind in OWN_CLAUSE for e in part)

    commas, in_rest = [], False
    for k, e in enumerate(elems):
        if e.kind == "rest":
            in_rest = True
        elif e.kind == "punct" and e.text in CLAUSE_BREAKS:
            if in_rest and e.text == "," and k and elems[k - 1].kind == "name" and names_only(k + 1):
                commas.append(spans[e.pos])
            else:
                in_rest = False
    for a, b in reversed(commas):
        text = text[:a] + " và" + text[b:]
    return text


def join_names(sentence: str, items: Sequence[str | LineItem]) -> tuple[str, dict[str, str]]:
    """The sentence with each multi-word name written as one word, and {one word: name as written}."""
    text = nfc(sentence)
    toks, spans, elems = _annotate(text, items)
    kind = {e.pos: e.kind for e in elems}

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
    s = rules.parse_split(join_rest_lists(joined, items), items)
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
