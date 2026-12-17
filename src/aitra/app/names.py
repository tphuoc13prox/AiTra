"""Cheap cross-check between the sentence and the people a parser returned.

Both parsers can lose or invent a name, and the amounts then look fine. The page shows these lists
as questions next to the assignment; nothing is changed automatically.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from pydantic import BaseModel, Field

from aitra.parser.rules import KIN_PREFIXES, PHRASES, SELF_NAME, SELF_PRONOUNS, STOPWORDS
from aitra.parser.text import fold
from aitra.schema import SplitInstruction

_WORD = re.compile(r"[^\W\d_]+")
# Accented, not folded: "Bảo" and "Minh" are names although "bao" and "mình" are keywords.
_KEYWORDS = STOPWORDS | {w for phrases in PHRASES.values() for p in phrases for w in p.split()}


class ItemGroup(BaseModel):
    item: int = Field(description="Line of the bill named right before the list.")
    name: str = Field(description="That line's name, to notice later edits of the bill.")
    said: str = Field(description="The words of the sentence that named it, as written.")
    people: list[str]


class NameCheck(BaseModel):
    missing: list[str] = Field(default_factory=list, description="Look like names in the sentence, but nobody has them.")
    invented: list[str] = Field(default_factory=list, description="People whose name is not in the sentence.")
    shared: list[str] = Field(default_factory=list, description="Listed after 'chia đều', but no group is these people.")
    shared_rest: bool = Field(False, description="The list is about the lines nobody named ('còn lại chia đều ...').")
    rest_said: bool = Field(False, description="The sentence says who gets the other lines ('còn lại ...').")
    items: list[ItemGroup] = Field(default_factory=list, description=(
        "'Tiger chia đều cho A, B, C' where the line is not given to A, B, C. Only when the words before "
        "'chia đều' match exactly one line of the bill."))


def _words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text))


_SHARE = re.compile(r"(?P<rest>(?:còn lại|the rest|rest)\W*(?:thì |là )?\s*)?(?:chia đều|share đều|chia|share|split)"
                    r"(?: ra| lại)?(?:\s+(?:cho|giữa|là))?[\s:]+", re.IGNORECASE)
_REST = re.compile(rf"\b(?:{'|'.join(fold(p) for p in PHRASES['rest'])})\b")
_SEPARATOR = re.compile(r"\s*(?:,\s*(?:và\s+)?|&|\+|\s(?:và|với|and)\s)\s*")
_END = re.compile(r"\s*(?:$|[,;.!?&+)]|(?:và|với|and|nha|nhé|nhá|nhen|ha|hen|đi|luôn|thôi|ạ|còn|rồi)\b)", re.IGNORECASE)


# Words that may stand between a clause start and "chia đều" without naming anything ("món tiger thì").
_FILLER = {"mon", "phan", "thi", "la", "tien", "cac", "nhung", "may", "con", "cua", "rieng", "cai", "tat", "ca"}
_CLAUSE_START = re.compile(r"[.;:!?,\n]")


def _sublist(a: list[str], b: list[str]) -> bool:
    return 0 < len(a) <= len(b) and any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))


def _items_before(text: str, at: int, people: list[str], item_names: list[str]) -> tuple[list[int], str]:
    """Lines of the bill named between the start of the clause and ``at``, and those words as written.

    Plain word matching, diacritics and case ignored: "Tiger" names "Bia Tiger", "bia tiger lon" names
    "Tiger". Words of a person's name, or no words left besides fillers, name nothing.
    """
    head = text[:at]
    said = head[max((m.end() for m in _CLAUSE_START.finditer(head)), default=0):].strip()
    words = [w for w in (fold(x) for x in _words(said)) if w not in _FILLER]
    names = {fold(w) for p in people for w in _words(p)}
    if not words or any(w in names for w in words):
        return [], said
    lines = [[fold(w) for w in _words(n)] for n in item_names]
    return [i for i, ws in enumerate(lines) if _sublist(words, ws) or _sublist(ws, words)], said


def _share_lists(text: str, people: list[str]):
    """Each "chia đều" followed by more than one person: (match, people in order)."""
    if not people:
        return
    spoken = [(re.escape(unicodedata.normalize("NFC", p)), p) for p in sorted(people, key=len, reverse=True)]
    names = "|".join(p for p, _ in spoken)
    if SELF_NAME in people:
        names += "|" + "|".join(SELF_PRONOUNS)
    person = re.compile(rf"(?:(?:{'|'.join(KIN_PREFIXES)})\s+)?(?P<name>{names})\b")
    for share in _SHARE.finditer(text):
        found, at = [], share.end()
        while (m := person.match(text, at)) and _END.match(text, m.end()):
            name = m["name"]
            found.append(SELF_NAME if name in SELF_PRONOUNS else name)
            sep = _SEPARATOR.match(text, m.end())
            if not sep:
                break
            at = sep.end()
        if len(set(found)) > 1:
            yield share, list(dict.fromkeys(found))


def listed_after_share(text: str, people: list[str], item_names: Iterable[str] = ()) -> tuple[list[str], bool]:
    """The people listed right after "chia đều", and whether the list is about the remaining lines.

    "chia đều Phước, Khôi và Nam" -> all three; "chia đều Phước, Khôi, Nam bao" -> Phước, Khôi: a name
    that goes on with another word starts something new. A single name is not a list. A list that
    follows the name of a line ("Tiger chia đều cho ...") is about that line: see ``item_groups``.
    """
    item_names = list(item_names)
    for share, found in _share_lists(text, people):
        if share["rest"] or not _items_before(text, share.start(), people, item_names)[0]:
            return found, bool(share["rest"])
    return [], False


def item_groups(text: str, people: list[str], item_names: Iterable[str]) -> list[ItemGroup]:
    """'Tiger chia đều cho A, B': the one line named before each list, when exactly one line matches."""
    item_names = list(item_names)
    out = []
    for share, found in _share_lists(text, people):
        if share["rest"]:
            continue
        lines, said = _items_before(text, share.start(), people, item_names)
        if len(lines) == 1:
            out.append(ItemGroup(item=lines[0], name=item_names[lines[0]], said=said, people=found))
    return out


def check_names(sentence: str, instruction: SplitInstruction, item_names: Iterable[str]) -> NameCheck:
    people = instruction.people
    item_names = list(item_names)
    text = unicodedata.normalize("NFC", sentence)
    known = {fold(w) for p in people for w in _words(p)}
    dishes = {fold(w) for n in item_names for w in _words(n)}

    missing: list[str] = []
    last_end = None  # end of the previous missing word, to keep "Hoàng Linh" together
    for m in _WORD.finditer(text):
        w = m.group()
        if not w[0].isupper() or w.lower() in _KEYWORDS or fold(w) in known or fold(w) in dishes:
            continue
        if last_end is not None and text[last_end:m.start()].isspace():
            missing[-1] += " " + w
        else:
            missing.append(w)
        last_end = m.end()

    said = {fold(w) for w in _words(text)}
    invented = [p for p in people if p != SELF_NAME and not re.fullmatch(r"Người \d+", p)
                and not all(fold(w) in said for w in _words(p))]

    shared, is_rest = listed_after_share(text, people, item_names)
    is_rest = is_rest or not instruction.assignments
    groups = [set(instruction.default_people or people)]
    if not is_rest:
        groups += [set(a.people) for a in instruction.assignments]
    payers = {t.payer for t in instruction.treats}  # "chia đều Phước, Khôi, Nam bao": Nam may be left out
    if set(shared) in groups or set(shared) in [g - payers for g in groups]:
        shared = []

    def owners(i: int) -> set[str]:
        a = next((a for a in instruction.assignments if a.item == i), None)
        return set(a.people) if a else set(instruction.default_people or people)

    items = [g for g in item_groups(text, people, item_names) if set(g.people) != owners(g.item)]
    return NameCheck(missing=list(dict.fromkeys(missing)), invented=invented, shared=shared,
                     shared_rest=bool(shared) and is_rest, rest_said=bool(_REST.search(fold(text))), items=items)
