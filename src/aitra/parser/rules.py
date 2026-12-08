"""Keyword-rule split parser: the Gate 3 baseline (and v1 fallback if the fine-tune loses).

    parse_split("Phước phở bò + trà đá, Khôi cơm tấm, nước ngọt chia đều", item_names)

How it works, in order:

1. The sentence is cut into clauses at , ; . ! ? and before "còn lại"/"rest".
2. Multi-word keywords are tagged first (longest match): everyone ("mọi người"), rest
   ("còn lại"), share ("chia đều", "share"), treat ("bao", "trả"), exclusion ("trừ"),
   categories ("đồ uống", "drink", "nước ngọt").
3. Item mentions are matched against the receipt's item names, longest contiguous token run
   first, accent-aware ('trả' is not 'trà' when the sentence has diacritics). A mention that
   fits several items equally ("bia" with two beer lines) refers to all of them.
4. People are capitalized words that are not keywords or items, plus self pronouns
   ("tôi/tui/mình" → "Tôi"); kinship prefixes before a name ("anh Nam") are dropped.
5. Each clause is read as one of: rest, treat, exclusion, share, ownership. Ownership clauses
   are split into segments at each new name, so "Phước phở bò Khôi cơm tấm" works without a
   comma. A number before an item is a weight ("Phước 2 bia"); a segment with a name and a
   number but no item reuses the last weighted item ("..., Nam 1").

The parser does no arithmetic and never invents item indices outside the list.
Wording here is code (keyword lists), not training data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from aitra.parser.canonical import assignment_from_counts
from aitra.parser.text import Token, fold, has_diacritics, tokenize, tokens_equal
from aitra.schema import Assignment, LineItem, SplitInstruction, Treat


class ParseError(ValueError):
    """The rules could not produce a valid SplitInstruction (e.g. no person found)."""


SELF_NAME = "Tôi"

# Keyword phrases, accented lowercase. Longest phrases are matched first.
PHRASES: dict[str, list[str]] = {
    "everyone": [
        "mọi người", "cả bàn", "cả nhóm", "tất cả", "cả bọn", "cả nhà", "cả lũ", "ai cũng",
        "everyone", "everybody", "all", "anh em", "tụi mình", "bọn mình", "chúng mình", "chúng ta",
    ],
    "rest": ["phần còn lại", "mấy món còn lại", "món còn lại", "còn lại", "the rest", "rest"],
    "share": [
        "chia đều", "share đều", "chia đôi", "chia ba", "cưa đôi", "chia", "share", "split",
        "chung", "góp", "cùng", "ăn chung", "uống chung",
    ],
    "treat": [
        "bao hết", "trả hết", "bao trọn", "bao luôn", "bao", "khao", "mời", "trả", "treat",
        "treats", "pay", "pays",
    ],
    "exclude": ["ngoại trừ", "trừ", "except", "không tính", "không"],
    "cat_drink": ["đồ uống", "nước uống", "thức uống", "nước ngọt", "drinks", "drink", "nước"],
    "cat_food": ["đồ ăn", "món ăn", "đồ nhậu", "food"],
    "whole": ["cả bữa", "hết", "toàn bộ", "nguyên bữa", "bữa này", "tất"],
}

# Words that are never names (accented lowercase). Clause-initial capitalized filler lands here.
# Number words ("Năm", "Ba", "Tư") and "Minh"/"An" are NOT here: they are common names.
STOPWORDS = {
    "thì", "là", "nha", "nhé", "nhá", "đi", "ha", "nhen", "với", "và", "của", "hết", "bữa", "này",
    "hôm", "nay", "tiền", "phần", "cho", "món", "mỗi", "người", "riêng", "ăn", "uống", "gọi", "kêu",
    "lấy", "còn", "lại", "chia", "đều", "bao", "trả", "khao", "mời", "share", "split", "rest", "the",
    "treat", "pay", "pays", "treats", "all", "trừ", "ngoại", "không", "tính", "cùng", "chung", "góp",
    "cả", "tất", "bàn", "nhóm", "bọn", "tụi", "chúng", "luôn", "trọn", "để", "nếu", "nữa", "thêm",
    "and", "with", "for", "everyone", "everybody", "except", "drink", "drinks", "food", "ok", "oke",
    "okay", "vậy", "rồi", "à", "ừ", "ơi", "nhau", "mình", "tui", "tôi", "tao", "tớ", "chị", "anh",
    "em", "cô", "chú", "bác", "ông", "bà", "lon", "chai", "ly", "cốc", "tô", "dĩa", "đĩa", "cái",
    "xiên", "suất", "két", "chén", "bát", "miếng", "dùm", "giùm", "giúp", "hộ", "những",
    "nhiều", "ít", "đồ", "thức", "toàn", "bộ", "nguyên", "được", "sẽ", "đã", "đang", "nhỉ", "ai",
    "cũng", "vụ", "tiếp", "trước", "sau", "khi", "lúc", "tối", "trưa", "hôm", "qua",
}
_STOP_FOLDED = {fold(w) for w in STOPWORDS}


# Common given names whose unaccented form is also a filler word ("Minh"/"mình", "An"/"ăn").
NAME_LIKE = {"minh", "an", "binh", "sang"}


def _is_stop(tok: Token, accented: bool) -> bool:
    if tok.is_capitalized and tok.folded in NAME_LIKE and tok.lower not in STOPWORDS:
        return False
    return tok.lower in STOPWORDS or (not accented and tok.folded in _STOP_FOLDED)


SELF_PRONOUNS = {"tôi", "toi", "tui", "tao", "tớ", "mình"}
GROUP_BEFORE_SELF = {"bọn", "tụi", "chúng", "nhóm", "cả"}
KIN_PREFIXES = {"anh", "chị", "em", "cô", "chú", "bác", "ông", "bà", "thằng", "con", "bé"}

UNITS = {
    "lon", "chai", "ly", "cốc", "phần", "tô", "dĩa", "đĩa", "cái", "xiên", "con", "suất", "két",
    "chén", "bát", "miếng", "cây", "gói", "hũ", "bình", "ca", "que", "trái", "quả", "đôi",
}
NUMBER_WORDS = {
    "một": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8,
    "chín": 9, "mười": 10,
}

# Item-name tokens ignored when matching mentions to receipt lines (sizes, units, noise).
ITEM_NOISE = {"size", "l", "m", "s", "xl", "ly", "chai", "lon", "phan", "dia", "suat", "x"}

# Drink detection by the item name's first word(s), folded. Used for "bao nước"/"bao drink".
DRINK_HEADS = [
    "bia", "beer", "nuoc", "tra", "ca phe", "cafe", "coffee", "caphe", "coca", "coke", "pepsi",
    "sting", "7up", "fanta", "mirinda", "schweppes", "ruou", "sua", "sinh to", "soda", "redbull",
    "red bull", "bo huc", "revive", "aquafina", "lavie", "heineken", "tiger", "larue", "sapporo",
    "budweiser", "saigon", "333", "juice", "tea", "wine", "soju", "sake", "c2", "ken", "monster",
    "da chanh", "chanh muoi", "chanh day", "nuoc ep", "yaourt", "matcha", "cacao", "milo",
    "number one", "trà", "rau ma",
]


def is_drink(item_name: str) -> bool:
    f = " ".join(t.folded for t in tokenize(item_name) if t.is_word)
    return any(f == h or f.startswith(h + " ") for h in DRINK_HEADS)


# ----------------------------------------------------------------------------------------------
# Annotation


@dataclass
class Elem:
    kind: str  # name | item | num | everyone | rest | share | treat | exclude | whole | other
    pos: int
    text: str = ""
    items: tuple[int, ...] = ()  # for item
    soft: bool = False  # item mention from a category word, not a name match
    value: float = 0.0  # for num


@dataclass
class _ItemRef:
    tokens: list[str]  # accented lowercase tokens after noise removal


def _item_refs(names: Sequence[str]) -> list[_ItemRef]:
    refs = []
    for n in names:
        toks = [t.lower for t in tokenize(n) if t.is_word and t.folded not in ITEM_NOISE]
        refs.append(_ItemRef(toks))
    return refs


def _match_phrase(toks: list[Token], i: int, phrase: str, accented: bool) -> int:
    parts = phrase.split()
    if i + len(parts) > len(toks):
        return 0
    for k, p in enumerate(parts):
        if not tokens_equal(toks[i + k], p, accented):
            return 0
    return len(parts)


def _best_item_span(
    toks: list[Token], i: int, refs: list[_ItemRef], accented: bool
) -> tuple[int, tuple[int, ...], bool]:
    """Longest run toks[i:i+k] that appears contiguously in some item name. Ties → all items.

    The third value says whether a best match starts at the first word of its item name. People
    refer to dishes by their head word ("phở", "bia"), so a one-word match in the middle of a name
    ("hoa" in "Hồng trà hoa hồng", "nước" in "Mực chiên nước mắm") is weak evidence.
    """
    best_k, best, prefix = 0, [], False
    for idx, ref in enumerate(refs):
        rt = ref.tokens
        for start in range(len(rt)):
            k = 0
            while (
                i + k < len(toks)
                and start + k < len(rt)
                and toks[i + k].is_word
                and tokens_equal(toks[i + k], rt[start + k], accented)
            ):
                k += 1
            if k > best_k:
                best_k, best, prefix = k, [idx], start == 0
            elif k == best_k and k > 0:
                if idx not in best:
                    best.append(idx)
                prefix = prefix or start == 0
    return best_k, tuple(best), prefix


def _keyword_at(toks: list[Token], i: int, accented: bool) -> tuple[str, int]:
    best_kind, best_len = "", 0
    for kind, phrases in PHRASES.items():
        for ph in phrases:
            n = _match_phrase(toks, i, ph, accented)
            if n > best_len:
                best_kind, best_len = kind, n
    # Unaccented "moi"/"tra" are ambiguous ("mọi"/"mời", "trà"/"trả").
    if best_kind == "treat" and best_len == 1 and not accented and toks[i].folded in {"moi", "tra"}:
        nxt = toks[i + 1].folded if i + 1 < len(toks) else ""
        if toks[i].folded == "moi" and nxt == "nguoi":
            return "everyone", 2
        if toks[i].folded == "tra" and nxt not in {"phan", "cho", "het", "tien", ""} and not (
            i + 1 < len(toks) and toks[i + 1].is_capitalized
        ):
            return "", 0
    return best_kind, best_len


def _number_value(tok: Token) -> float | None:
    if tok.is_number:
        return float(tok.text)
    if tok.lower in NUMBER_WORDS and not tok.is_capitalized:
        return float(NUMBER_WORDS[tok.lower])
    return None


def _annotate(toks: list[Token], refs: list[_ItemRef], drinks: tuple[int, ...], foods: tuple[int, ...]) -> list[Elem]:
    accented = any(has_diacritics(t.text) for t in toks)
    # All-lowercase sentences: a clause-initial unknown word is taken as a name ("phuoc pho bo").
    lowercase_sentence = not any(t.is_capitalized for t in toks)
    elems: list[Elem] = []
    i = 0
    clause_start = True
    while i < len(toks):
        tok = toks[i]
        if not tok.is_word:
            elems.append(Elem("punct", i, tok.text))
            clause_start = tok.text in {",", ";", ".", "!", "?"}
            i += 1
            continue

        kind, klen = _keyword_at(toks, i, accented)
        ik, items, at_start = _best_item_span(toks, i, refs, accented)
        num = _number_value(tok)

        # Self pronouns as a person.
        if tok.lower in SELF_PRONOUNS and not (i > 0 and toks[i - 1].lower in GROUP_BEFORE_SELF):
            if not (tok.lower == "mình" and kind == "everyone"):
                elems.append(Elem("name", i, SELF_NAME))
                i += 1
                clause_start = False
                continue

        # A number: weight if followed by unit/item, else a bare number (ellipsis "Nam 1").
        if num is not None and (tok.is_number or _next_is_unit_or_item(toks, i + 1, refs, accented)):
            elems.append(Elem("num", i, tok.text, value=num))
            i += 1
            while i < len(toks) and toks[i].lower in UNITS:
                i += 1
            clause_start = False
            continue

        # Prefer a real item match over a category/keyword when it is at least as long, except:
        # keyword verbs never count as single-word item matches, and a single word matched in the
        # middle of an item name loses to any keyword ("nước" in "Mực chiên nước mắm") and to a
        # capitalized word, which is then read as a name ("Hoa" vs "Hồng trà hoa hồng").
        single_kw = ik == 1 and (
            kind in {"treat", "share", "rest", "exclude", "everyone", "whole"}
            or _is_stop(tok, accented)
            or (bool(kind) and not at_start)
        )
        cap_name_like = ik == 1 and tok.is_capitalized and not tok.is_number and (not clause_start or not at_start)
        if ik > 0 and ik >= klen and not single_kw and not cap_name_like and not tok.is_number:
            elems.append(Elem("item", i, " ".join(t.text for t in toks[i : i + ik]), items=items))
            i += ik
            clause_start = False
            continue

        if kind:
            if kind in {"cat_drink", "cat_food"}:
                cat = drinks if kind == "cat_drink" else foods
                if cat:
                    elems.append(Elem("item", i, " ".join(t.text for t in toks[i : i + klen]), items=cat, soft=True))
            else:
                elems.append(Elem(kind, i, " ".join(t.text for t in toks[i : i + klen])))
            i += klen
            clause_start = False
            continue

        # Names: capitalized, not filler. Kinship prefix + capitalized word → the word.
        if tok.lower in KIN_PREFIXES and i + 1 < len(toks) and toks[i + 1].is_capitalized and toks[i + 1].is_word:
            i += 1
            continue
        if (tok.is_capitalized or (lowercase_sentence and clause_start)) and not _is_stop(tok, accented) and not tok.is_number:
            elems.append(Elem("name", i, tok.text))
            i += 1
            clause_start = False
            continue
        # Lowercase word right before a treat verb ("nam bao") is the payer.
        if not tok.is_capitalized and not _is_stop(tok, accented) and i + 1 < len(toks):
            nk, _ = _keyword_at(toks, i + 1, accented)
            if nk == "treat" and not tok.is_number:
                elems.append(Elem("name", i, tok.text))
                i += 1
                clause_start = False
                continue
        elems.append(Elem("other", i, tok.text))
        i += 1
        clause_start = False
    return elems


def _next_is_unit_or_item(toks: list[Token], j: int, refs: list[_ItemRef], accented: bool) -> bool:
    if j >= len(toks):
        return False
    if toks[j].lower in UNITS:
        return True
    k, _, _ = _best_item_span(toks, j, refs, accented)
    return k > 0


def _split_clauses(elems: list[Elem]) -> list[list[Elem]]:
    clauses: list[list[Elem]] = [[]]
    for e in elems:
        if e.kind == "punct":
            if e.text in {",", ";", ".", "!", "?"} and clauses[-1]:
                clauses.append([])
            continue
        if e.kind == "rest" and clauses[-1]:
            clauses.append([])
        clauses[-1].append(e)
    return [c for c in clauses if c]


# ----------------------------------------------------------------------------------------------
# Interpretation


@dataclass
class _State:
    people: list[str] = field(default_factory=list)
    hard: dict[int, list[tuple[str, float | None]]] = field(default_factory=dict)
    soft: dict[int, list[tuple[str, float | None]] | str] = field(default_factory=dict)
    everyone_items: set[int] = field(default_factory=set)
    all_but: dict[int, list[str]] = field(default_factory=dict)
    default_people: list[str] | None = None
    default_all_but: list[str] | None = None
    treats: list[tuple[str, list[str] | None, list[int] | None, bool]] = field(default_factory=list)
    last_owner: list[str] = field(default_factory=list)
    last_weighted: Elem | None = None
    count_people: int | None = None

    def add_person(self, name: str) -> None:
        if name not in self.people:
            self.people.append(name)


def _names(clause: list[Elem]) -> list[str]:
    out: list[str] = []
    for e in clause:
        if e.kind == "name" and e.text not in out:
            out.append(e.text)
    return out


def _has(clause: list[Elem], kind: str) -> bool:
    return any(e.kind == kind for e in clause)


def _assign(st: _State, item_elem: Elem, owners: list[tuple[str, float | None]], replace: bool = False) -> None:
    target = st.soft if item_elem.soft else st.hard
    for idx in item_elem.items:
        if replace or idx not in target or isinstance(target.get(idx), str):
            target[idx] = []
        cur = target[idx]
        assert isinstance(cur, list)
        for name, w in owners:
            if all(n != name for n, _ in cur):
                cur.append((name, w))
        if not item_elem.soft:
            st.everyone_items.discard(idx)
            st.all_but.pop(idx, None)


def _mark_everyone(st: _State, item_elem: Elem) -> None:
    for idx in item_elem.items:
        if item_elem.soft:
            st.soft[idx] = "everyone"
        else:
            st.hard.pop(idx, None)
            st.everyone_items.add(idx)


def _interpret(clause: list[Elem], st: _State, n_items: int) -> None:
    names = _names(clause)
    for n in names:
        st.add_person(n)
    items = [e for e in clause if e.kind == "item"]

    # "N người" with no names → placeholder people.
    for a, b in zip(clause, clause[1:]):
        if a.kind == "num" and b.kind == "other" and fold(b.text) == "nguoi":
            st.count_people = int(a.value)

    if _has(clause, "rest"):
        if _has(clause, "treat") and names:
            st.treats.append((names[0], None, None, True))  # covers the unassigned items
        elif _has(clause, "exclude") and names:
            st.default_all_but = names
        else:
            st.default_people = names or None
        return

    if _has(clause, "treat"):
        tpos = next(e.pos for e in clause if e.kind == "treat")
        before = [e.text for e in clause if e.kind == "name" and e.pos < tpos]
        after = [e.text for e in clause if e.kind == "name" and e.pos > tpos]
        if before:
            payer, covers = before[-1], after or None
        elif after:
            payer, covers = after[0], after[1:] or None
        else:
            return
        item_idx = sorted({i for e in items for i in e.items}) or None
        st.treats.append((payer, covers, item_idx, False))
        return

    if _has(clause, "exclude"):
        xpos = next(e.pos for e in clause if e.kind == "exclude")
        xtext = fold(next(e.text for e in clause if e.kind == "exclude"))
        excluded = [e.text for e in clause if e.kind == "name" and (e.pos < xpos if xtext == "khong" else e.pos > xpos)]
        if not excluded:
            excluded = names
        if items:
            for e in items:
                for idx in e.items:
                    st.hard.pop(idx, None)
                    st.everyone_items.discard(idx)
                    st.all_but[idx] = excluded
        elif excluded:
            st.default_all_but = excluded
        return

    share = _has(clause, "share")
    everyone = _has(clause, "everyone")

    # Segment at each new name that follows items/numbers.
    segments: list[tuple[list[str], list[Elem]]] = []
    cur_names: list[str] = []
    cur_rest: list[Elem] = []
    for e in clause:
        if e.kind == "name":
            if cur_rest and any(x.kind in {"item", "num"} for x in cur_rest):
                segments.append((cur_names, cur_rest))
                cur_names, cur_rest = [], []
            if e.text not in cur_names:
                cur_names.append(e.text)
        else:
            cur_rest.append(e)
    segments.append((cur_names, cur_rest))

    for seg_names, seg in segments:
        seg_items: list[tuple[Elem, float | None]] = []
        pending_num: float | None = None
        bare_nums: list[float] = []
        for e in seg:
            if e.kind == "num":
                if pending_num is not None:
                    bare_nums.append(pending_num)
                pending_num = e.value
            elif e.kind == "item":
                seg_items.append((e, pending_num))
                pending_num = None
        if pending_num is not None:
            bare_nums.append(pending_num)
        if share:
            # a number right after "chia" is a head count, not a weight
            seg_items = [(e, None) for e, _ in seg_items]
            bare_nums = []

        if not seg_items:
            if seg_names and bare_nums and st.last_weighted is not None:
                _assign(st, st.last_weighted, [(seg_names[0], bare_nums[0])])
            elif share and not seg_names and not everyone and st.last_owner == [] and not items:
                pass
            continue

        if share or everyone:
            if seg_names and not everyone:
                for e, _ in seg_items:
                    _assign(st, e, [(n, None) for n in seg_names], replace=True)
            else:
                for e, _ in seg_items:
                    _mark_everyone(st, e)
            continue

        owners = seg_names or st.last_owner
        if not owners:
            continue
        for e, w in seg_items:
            if w is not None and len(owners) == 1:
                _assign(st, e, [(owners[0], w)])
                st.last_weighted = e
            else:
                _assign(st, e, [(n, None) for n in owners])
        st.last_owner = owners


def _from_pairs(idx: int, pairs: list[tuple[str, float | None]], quantity: float | None) -> Assignment:
    """Owners of one line; numbers said in the sentence are counts ("Phước 2 bia")."""
    names = [n for n, _ in pairs]
    if all(w is None for _, w in pairs):
        return Assignment(item=idx, people=names)
    counts = [w if w is not None else 1.0 for _, w in pairs]
    return assignment_from_counts(idx, names, counts, quantity)


def parse_split(sentence: str, items: Sequence[str | LineItem]) -> SplitInstruction:
    """Parse a Vietnamese split sentence against the receipt's item list (rules baseline).

    Pass ``LineItem``s when the receipt is known: their ``quantity`` decides whether
    "Phước 2 bia" means 2 of the line (``units``, rest to default_people) or a relative share.
    """
    names = [it.name if isinstance(it, LineItem) else str(it) for it in items]
    quantities = [it.quantity if isinstance(it, LineItem) else 1.0 for it in items]  # none printed = 1
    n_items = len(names)
    refs = _item_refs(names)
    drinks = tuple(i for i, n in enumerate(names) if is_drink(n))
    foods = tuple(i for i in range(n_items) if i not in drinks)

    toks = tokenize(sentence)
    elems = _annotate(toks, refs, drinks, foods)
    st = _State()
    for clause in _split_clauses(elems):
        _interpret(clause, st, n_items)

    for payer, covers, _, _ in st.treats:
        st.add_person(payer)
        for c in covers or []:
            st.add_person(c)
    if not st.people:
        if st.count_people and st.count_people > 0:
            st.people = [f"Người {i + 1}" for i in range(st.count_people)]
        else:
            raise ParseError("no person found in the sentence")
    people = st.people

    final: dict[int, Assignment] = {}
    for idx, val in st.soft.items():
        if idx in st.hard or idx in st.everyone_items or idx in st.all_but:
            continue
        if val == "everyone":
            final[idx] = Assignment(item=idx, people=list(people))
        else:
            assert isinstance(val, list)
            final[idx] = _from_pairs(idx, val, quantities[idx])
    for idx in st.everyone_items:
        final[idx] = Assignment(item=idx, people=list(people))
    for idx, excl in st.all_but.items():
        rest = [p for p in people if p not in excl]
        if rest:
            final[idx] = Assignment(item=idx, people=rest)
    for idx, pairs in st.hard.items():
        final[idx] = _from_pairs(idx, pairs, quantities[idx])

    default = st.default_people
    if st.default_all_but:
        default = [p for p in people if p not in st.default_all_but] or None
    if default is not None and set(default) == set(people):
        default = None

    assigned = set(final)
    treats = []
    for payer, covers, tri, rest_only in st.treats:
        if rest_only:
            tri = sorted(set(range(n_items)) - assigned) or None
        treats.append(Treat(payer=payer, covers=covers, items=tri))

    assignments = []
    for idx in sorted(final):
        a = final[idx]
        if not 0 <= idx < n_items:
            continue
        if default is None and a.weights is None and a.units is None and set(a.people) == set(people):
            continue  # same as the default: leave it out (canonical form is compared anyway)
        assignments.append(a)
    return SplitInstruction(people=people, assignments=assignments, default_people=default, treats=treats)
