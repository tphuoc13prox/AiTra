"""Seed patterns, joiners and person names written by Qwen3-4B, selected automatically by code.

Amendment 2026-12-09 of docs/experiments/split-data-gen-plan.md: Phuoc does not write or read the
seeds. Claude writes only the prompts below (code, never in any pair). The prompts describe slots,
families and styles in words, with no example sentence. Every seed line, joiner and name is model
output, and it is kept or dropped by the rules fixed in that amendment:

1. ``seeds.validate`` passes;
2. no exact duplicate (normalized text) and no near duplicate (token Jaccard >= 0.8, same family);
3. 5 fills on S2 v1 train receipts: valid truth, and all 5 pass ``check_invariants`` (Amendment
   2026-12-10; the 2026-12-09 rule, Qwen3-4B's zero-shot parse >= 4/5, selected nothing and is kept
   only as information);
4. random pick (seed 1209): 4 lines per main family, 3 per treat family, styles round-robin; lines
   the coordinator rejects for meaning (``--reject``) are replaced by the next in the same cell;
5. joiners kept only if one candidate line has ``{X} joiner {Y}`` (X, Y name slots); names on the
   pronoun list or contained in another name are dropped (Amendment 2026-12-10).

    PYTHONPATH=src python -m aitra.data.splits.seedgen \
        --out D:/AiTraData/synthetic/splits/seeds --receipts D:/AiTraData/synthetic/receipts/v1 \
        --summary results/split-data-gen/seeds_summary.json

Outputs are cached per request (``requests.jsonl``), so the selection re-runs on CPU with no model
call. ``meaning_check.md`` lists the selected lines with one filled example for the coordinator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from aitra.data.splits.items import load_receipt_item_lists
from aitra.data.splits.families import FAMILIES
from aitra.data.splits.sample import MAIN_FAMILIES, TREAT_FAMILIES, SampleError, drink_safe, sample_example
from aitra.data.splits.seeds import SLOT_RE, SeedError, SeedPattern, load_seeds, validate
from aitra.data.splits.verify import check_invariants, rules_agree
from aitra.eval.metrics import NonCanonical
from aitra.parser.canonical import canonical, exact_match
from aitra.parser.prompt import parse_json_output, zero_shot_messages
from aitra.parser.rules import (DRINK_HEADS, ITEM_NOISE, KIN_PREFIXES, NAME_LIKE, PHRASES, SELF_PRONOUNS,
                                STOPWORDS, UNITS)
from aitra.parser.text import Token, fold, has_diacritics, tokenize, tokens_equal
from aitra.schema import LineItem, SplitInstruction

SEED = 1209
FAMILY_ORDER = ("deu", "rieng", "con_lai", "sl", "sl_le", "nhom", "bao", "bao_mon", "bao_nuoc", "tra_phan", "tru")
PER_CELL = 4
N_FILLS, MAX_FILL_TRIES = 5, 50
JACCARD_MAX = 0.8
QUOTA = {f: (4 if f in MAIN_FAMILIES else 3) for f in FAMILY_ORDER}
NAMES_MIN, NAMES_MAX, NAME_ROUNDS = 50, 60, 3
DEV_UNSEEN_GROUPS = (("deu", "rieng", "con_lai"), ("sl", "nhom"), ("tru",), TREAT_FAMILIES)
MAX_NEW_TOKENS = 256
RT_MAX_NEW_TOKENS = 320
# Amendment 2026-12-10: names dropped as pronouns / forms of address.
PRONOUNS = ("Cậu", "Tôi", "Mình", "Tui", "Tớ", "Tao", "Mày", "Ta", "Anh", "Chị", "Em", "Bạn", "Ông", "Bà", "Cô",
            "Chú", "Bác", "Dì", "Cháu", "Con", "Bố", "Mẹ", "Ba", "Má")

# ------------------------------------------------------------------------------------------------
# Prompts (Claude-written instructions; never stored in a pair). No example sentences.

SEED_SYSTEM = """You write message templates for a Vietnamese bill-splitting app. After a meal with friends, one person types a short message in Vietnamese saying how to split the bill, the way friends type in a group chat. You write such messages, but with slot tokens in curly braces in place of real names, dishes and numbers. The app fills the slots later.

Slot tokens (use only these, exactly as written, in capital letters):
{A}, {B}, {C}, {D}: the names of people at the table. The same token always means the same person.
{NGUOI}: the list of everyone at the table, written out by the app.
{N}: the number of people at the table, as a digit.
{MON}: one or two dishes or drinks from the bill, written out by the app.
{MON_A}, {MON_B}, {MON_C}, {MON_D}: the dishes that person {A} (or {B}, {C}, {D}) had alone. Whenever you use {MON_A}, also write {A} in the same template, and so on.
{SL_A}, {SL_B}, {SL_C}, {SL_D}: how many portions of {MON} person {A} (or {B}, {C}, {D}) had, as a digit. Whenever you use {SL_A}, also write {A}.

Never write a real name, dish, drink or number yourself: always use the slot tokens. Write the words between the slots in Vietnamese. Output only the templates, one per line, with no numbering, no quotes and no explanation."""

FAMILY_MEANING = {
    "deu": "Everything on the bill is split equally among everyone at the table. Name the people with {NGUOI}, or with at least two of {A}, {B}, {C}, or give the head count with {N}.",
    "rieng": "Some people pay alone for what they had by themselves: {A} had {MON_A}, and maybe {B} had {MON_B}. Everything else on the bill is split equally among everyone. Use at least one {MON_X} token together with its person's name token.",
    "con_lai": "One or two people pay alone for what they had by themselves ({A} for {MON_A}, maybe {B} for {MON_B}). The rest of the bill is shared only by the other people named in the template, who had no dish of their own (for example {C} and {D}). Use at least one {MON_X} with its name token and at least one other name token without its own dish. Do not use {NGUOI}.",
    "sl": "{MON} is counted per person: {A} had {SL_A} portions of it and {B} had {SL_B} portions (maybe also {C} with {SL_C}). Together they had all of {MON}. Everything else is split equally among everyone. Use {MON} and at least two {SL_X} tokens, each with its name token.",
    "sl_le": "{A} had {SL_A} portions of {MON} (maybe {B} had {SL_B}). The remaining portions of {MON} and everything else are split equally among everyone. Use {MON} and at least one {SL_X} token with its name token.",
    "nhom": "{MON} is shared equally only by some of the people, at least two named ones (for example {A} and {B}). The others at the table do not pay for {MON}. Everything else is split equally among everyone. Use {MON}, at least two name tokens without their own dish, and also {NGUOI} (everyone at the table) or another person with a dish of their own ({C} with {MON_C}).",
    "bao": "{A} pays the whole bill for everyone: {A} treats the table. Use {A}.",
    "bao_mon": "{A} pays for {MON} for everyone: {A} treats the table to {MON}. The rest of the bill is split as usual. Use {A} and {MON}.",
    "bao_nuoc": "{A} pays for all the drinks for everyone. The app knows which lines are drinks, so refer to the drinks with a general word, not with a slot. The rest of the bill is split as usual. Use {A}.",
    "tra_phan": "{A} pays {B}'s share: {B} does not pay, and {A} pays for {B}. Everyone else pays their own share. Use {A} and {B}.",
    "tru": "{MON} is shared by everyone at the table except {A}, who did not have any of it. Everything else is split equally among everyone. Use {A}, {MON}, and {NGUOI} or at least three name tokens.",
}

STYLES = {
    "a": "Standard Vietnamese with full diacritics, in a casual chat tone.",
    "b": "Vietnamese typed without any diacritics (no accent marks at all), in a casual chat tone.",
    "c": "Casual chat with Vietnamese chat abbreviations such as k, ko, ok, ae, ny.",
    "d": "Vietnamese mixed with English words, the way young Vietnamese people chat (for example share, bao all, drink).",
    "e": "Very short, with no commas or other punctuation.",
}

CELL_USER = """Meaning of every template: {meaning}
Style: {style}
Write {k} different templates with this meaning and this style. Vary the wording and the word order."""

NAME_KINDS = (
    "male given names, written with full diacritics",
    "female given names, written with full diacritics",
    "given names (male and female) written without diacritics, the way people type them on a phone without accents",
    "Southern Vietnamese birth-order names that friends use as nicknames, without any kinship word in front",
    "short nicknames that friends use for each other instead of their given names",
)
NAMES_USER = """List 15 different Vietnamese {kind}, as friends call each other in a group chat. One name per line, no numbering, no explanation."""

JOINERS_USER = """In Vietnamese chat messages, which short words or symbols do people use to join two names or two dishes in a list, in the sense of "and" or "with"? List up to 8, one per line, no explanation."""


def prompt_texts() -> dict[str, str]:
    return {"seed_system": SEED_SYSTEM, "cell_user": CELL_USER, "family_meaning": json.dumps(FAMILY_MEANING, sort_keys=True),
            "styles": json.dumps(STYLES, sort_keys=True), "names_user": NAMES_USER, "name_kinds": json.dumps(NAME_KINDS),
            "joiners_user": JOINERS_USER}


def prompt_hashes() -> dict[str, str]:
    return {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in prompt_texts().items()}


@dataclass(frozen=True)
class Request:
    index: int  # torch seed = SEED + index
    kind: str  # cell | names | joiners
    key: str  # "deu/a", "names/0/2", "joiners"
    messages: tuple

    @property
    def seed(self) -> int:
        return SEED + self.index


def cell_requests() -> list[Request]:
    out = []
    for fi, fam in enumerate(FAMILY_ORDER):
        for si, (style, desc) in enumerate(STYLES.items()):
            user = CELL_USER.format(meaning=FAMILY_MEANING[fam], style=desc, k=PER_CELL)
            out.append(Request(fi * len(STYLES) + si, "cell", f"{fam}/{style}",
                               ({"role": "system", "content": SEED_SYSTEM}, {"role": "user", "content": user})))
    return out


def joiner_request() -> Request:
    return Request(len(FAMILY_ORDER) * len(STYLES), "joiners", "joiners", ({"role": "user", "content": JOINERS_USER},))


def name_requests(round_: int) -> list[Request]:
    base = len(FAMILY_ORDER) * len(STYLES) + 1 + 1000 * round_
    return [Request(base + i, "names", f"names/{round_}/{i}", ({"role": "user", "content": NAMES_USER.format(kind=k)},))
            for i, k in enumerate(NAME_KINDS)]


# ------------------------------------------------------------------------------------------------
# Parsing model output

_MARKER = re.compile(r"^\s*(?:\d+\s*[.):]|[-*•–])\s*")
_QUOTES = "\"'`“”‘’«»"


def _clean_line(line: str) -> str:
    line = _MARKER.sub("", line.strip())
    return line.strip().strip(_QUOTES).strip()


def parse_pattern_lines(text: str) -> list[str]:
    """Every non-empty output line, cleaned. A line with a tab keeps the part after the last tab."""
    out = []
    for raw in text.splitlines():
        line = _clean_line(raw.split("\t")[-1])
        if line:
            out.append(line)
    return out


def parse_name_lines(text: str) -> list[str]:
    out = []
    for raw in text.splitlines():
        line = _clean_line(re.split(r"\s+[-–—:(]|[(:]", raw)[0])
        if line:
            out.append(line)
    return out


def parse_joiner_lines(text: str) -> list[str]:
    out = []
    for raw in text.splitlines():
        line = _clean_line(re.split(r"\s+[-–—(]|\(|:\s", raw)[0])
        if line and len(line) <= 12 and "|" not in line and len(line.split()) <= 2 and line not in out:
            out.append(line)
    return out


# ------------------------------------------------------------------------------------------------
# Names

_KEYWORDS = sorted({w for phrases in PHRASES.values() for ph in phrases for w in ph.split()}
                   | STOPWORDS | SELF_PRONOUNS | KIN_PREFIXES | UNITS | ITEM_NOISE
                   | {w for h in DRINK_HEADS for w in h.split()})


def item_first_words(receipts: list[list[tuple[str, float]]]) -> set[str]:
    words = set()
    for r in receipts:
        for name, _ in r:
            toks = [t for t in tokenize(name) if t.is_word]
            if toks:
                words.add(toks[0].lower)
    return words


def name_verdict(name: str, seen: set[str], first_words: set[str]) -> str:
    """'ok' or the first filter it fails: words | letters | duplicate | keyword:<w> | item:<w>."""
    words = name.split()
    if not 1 <= len(words) <= 2:
        return "words"
    if not all(ch.isalpha() or ch == " " for ch in name):
        return "letters"
    if name.casefold() in seen:
        return "duplicate"
    accented = has_diacritics(name)
    for w in words:
        tok = Token(w, w.lower(), fold(w))
        if tok.folded in NAME_LIKE:
            continue
        for key in _KEYWORDS:
            if tokens_equal(tok, key, accented):
                return f"keyword:{key}"
        for key in first_words:
            if tokens_equal(tok, key, accented):
                return f"item:{key}"
    return "ok"


def normalize_name(name: str) -> str:
    """Capitalize each word (the rules read people as capitalized words)."""
    return " ".join(w[:1].upper() + w[1:] for w in name.split())


def _same_word(name_word: str, other: str) -> bool:
    """The parser's comparison: as written (casefolded) if the name has diacritics, else folded."""
    if has_diacritics(name_word):
        return name_word.casefold() == other.casefold()
    return fold(name_word) == fold(other)


def filter_names_20261210(names: list[str]) -> tuple[list[str], list[dict]]:
    """Amendment 2026-12-10: drop pronouns, then names contained in another name (folded, whole words)."""
    log: list[dict] = []
    step1 = []
    for n in names:
        if fold(n) not in NAME_LIKE and len(n.split()) == 1 and any(_same_word(n, p) for p in PRONOUNS):
            log.append({"name": n, "verdict": "pronoun"})
        else:
            step1.append(n)
    folded = [fold(n).split() for n in step1]
    kept = []
    for i, n in enumerate(step1):
        w = folded[i]
        inside = next((step1[j] for j, o in enumerate(folded) if j != i and len(o) > len(w)
                       and any(o[k:k + len(w)] == w for k in range(len(o) - len(w) + 1))), None)
        same = next((step1[j] for j in range(i) if folded[j] == w), None)
        if inside:
            log.append({"name": n, "verdict": f"part_of:{inside}"})
        elif same:
            log.append({"name": n, "verdict": f"same_folded:{same}"})
        else:
            kept.append(n)
    return kept, log


def joiners_between_names(joiners: list[str], patterns: list[str]) -> list[str]:
    """Amendment 2026-12-10: joiners that stand between two name slots ``{X} j {Y}`` in some line."""
    kept = []
    for j in joiners:
        rx = re.compile(r"\{[A-D]\} +" + re.escape(j) + r" +\{[A-D]\}", re.IGNORECASE)
        if any(rx.search(p) for p in patterns):
            kept.append(j)
    return kept


# ------------------------------------------------------------------------------------------------
# Candidates


def _pattern_tokens(pattern: str) -> list[str]:
    out = []
    for m in re.finditer(r"\{[A-Z_]+\}|\w+", pattern):
        t = m.group(0)
        out.append(t if t.startswith("{") else fold(t))
    return out


def norm_pattern(pattern: str) -> str:
    return " ".join(_pattern_tokens(pattern))


def jaccard(a: str, b: str) -> float:
    sa, sb = set(_pattern_tokens(a)), set(_pattern_tokens(b))
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


NEGATIONS = ("khong", "ko", "k", "chang", "tru")  # folded; Amendment 2026-12-10 (meaning check)


def nhom_negated(pattern: str) -> bool:
    """A nhom line where {C} or {D} sits in a clause with a negation ("{C} và {D} không tham gia").

    The nhom filler puts every name without its own dish into the {MON} group, so such a line
    would get the opposite truth."""
    for clause in re.split(r"[,.;:!?–—-]|\bcòn\b|\bcon\b", pattern):
        if "{C}" in clause or "{D}" in clause:
            words = re.findall(r"\w+", fold(SLOT_RE.sub(" ", clause)))
            if any(w in NEGATIONS for w in words):
                return True
    return False


# Meaning check round 2 (Amendment 2026-12-10): constructions that keep coming back, made automatic.
_JOIN = r"(?:,|va|&|\+|voi|cung|toi|ngay|and|with)"
_REST = ("con lai", "the rest", "rest")


def _folded_words(text: str) -> list[str]:
    return re.findall(r"\w+", fold(SLOT_RE.sub(" ", text)).lower())


def rule_violation(fam: str, pattern: str) -> str | None:
    """Reason a line is invalid for its family under the round-2 rules, or None."""
    f = " ".join(fold(pattern).lower().split())
    if fam in ("rieng", "con_lai"):
        for clause in re.split(r"[.;:!?–—]|\bcòn\b|\bcon\b", pattern):
            c = " ".join(fold(clause).lower().split())
            names_joined = re.search(r"\{[a-d]\} ?" + _JOIN + r" ?\{[a-d]\}", c)
            dishes_joined = re.search(r"\{mon_[a-d]\} ?" + _JOIN + r" ?\{mon_[a-d]\}", c)
            if names_joined and dishes_joined:
                return f"{fam}: respectively construction (names joined and dishes joined)"
    if fam == "con_lai" and "{MON}" in pattern:
        return "con_lai: {MON} slot"
    if fam == "sl" and (any(k in f for k in ("chia deu", "deu gop", "split equally"))
                        or re.search(r"\bchia(?: \S+){1,2} deu\b", f)):  # "chia {MON} đều" too
        return "sl: says equal split"
    if fam == "nhom" and ("{C}" in pattern or "{D}" in pattern):
        # The nhom filler puts every name without its own dish into the {MON} group, so a {C}/{D}
        # outside the {MON} clause would get the item the sentence does not give them.
        mon_clauses = [c for c in re.split(r"[,.;:!?()–—-]", pattern) if "{MON}" in c]
        if not any("{C}" in c or "{D}" in c for c in mon_clauses):
            return "nhom: {C}/{D} outside the {MON} clause"
    if fam == "nhom":
        for clause in re.split(r"[,.;:!?–—-]|\bcòn\b(?! lại)|\bcon\b(?! lai)", pattern):
            if "{C}" in clause or "{D}" in clause:
                words = _folded_words(clause)
                joined = " ".join(words)
                if any(w in NEGATIONS for w in words):
                    return "nhom: {C}/{D} in a negated clause"
                if any(re.search(r"\b" + k + r"\b", joined) for k in _REST):
                    return "nhom: {C}/{D} in a 'rest' clause"
    if fam != "bao_nuoc" and re.search(r"\b(?:drinks?|uong|nuoc) \{mon\}|\{mon\} (?:drinks?|uong|nuoc)\b", f):
        return f"{fam}: drink word next to {{MON}}"
    return None


def candidates_from(outputs: dict[str, str]) -> list[dict]:
    """Candidate records from the cell outputs (first PER_CELL lines per cell), with steps 1–2 applied."""
    cands = []
    for req in cell_requests():
        fam, style = req.key.split("/")
        lines = parse_pattern_lines(outputs[req.key])[:PER_CELL]
        for j, line in enumerate(lines):
            c = {"id": f"c{req.index:02d}-{j}", "cell": req.key, "family": fam, "style": style, "pattern": line,
                 "status": None, "detail": None}
            if not SLOT_RE.search(line):
                c["status"] = "no_pattern"
            else:
                try:
                    validate(SeedPattern(id=c["id"], family=fam, pattern=line))
                    why = rule_violation(fam, line)
                    if why:
                        raise SeedError(why)
                except SeedError as e:
                    c["status"], c["detail"] = "invalid", str(e)
            cands.append(c)
    kept: list[dict] = []
    for c in cands:
        if c["status"]:
            continue
        for k in kept:
            if norm_pattern(k["pattern"]) == norm_pattern(c["pattern"]):
                c["status"], c["detail"] = "duplicate", f"same text as {k['id']}"
                break
            if k["family"] == c["family"] and jaccard(k["pattern"], c["pattern"]) >= JACCARD_MAX:
                c["status"], c["detail"] = "duplicate", f"jaccard >= {JACCARD_MAX} with {k['id']}"
                break
        else:
            kept.append(c)
    return cands


def fill_candidate(c: dict, joiners: list[str], names: list[str], receipts: list[list[tuple[str, float]]]) -> list[dict] | str:
    """N_FILLS fills of one candidate (deterministic per candidate id), or a drop reason."""
    rng = random.Random(f"{SEED}-{c['id']}")
    pattern = SeedPattern(id=c["id"], family=c["family"], pattern=c["pattern"])
    if FAMILIES[c["family"]].needs_drink:  # Amendment 2026-12-10, note 2
        receipts = [r for r in receipts if drink_safe([n for n, _ in r])]
    fills: list[dict] = []
    tries = 0
    while len(fills) < N_FILLS:
        if tries >= MAX_FILL_TRIES:
            return "cannot_fill"
        tries += 1
        r = rng.choice(receipts)
        items, qs = [n for n, _ in r], [q for _, q in r]
        try:
            ex = sample_example(rng, [pattern], joiners, names, items, qs)
        except SampleError:
            continue
        except ValidationError:
            return "bad_truth"
        try:
            canonical(ex.truth, len(ex.items), ex.quantities)
        except (NonCanonical, ValueError):
            return "bad_truth"
        fills.append({"k": len(fills), "example": ex})
    return fills


def roundtrip_messages(ex) -> list[dict[str, str]]:
    items = [LineItem(name=n, quantity=q, amount=0) for n, q in zip(ex.items, ex.quantities)]
    return zero_shot_messages(ex.sentence, items)


def roundtrip_ok(output: str, ex) -> bool:
    pred = parse_json_output(output, len(ex.items))
    return pred is not None and exact_match(pred, ex.truth, len(ex.items), ex.quantities)


# ------------------------------------------------------------------------------------------------
# Selection


def select(survivors: list[dict], seed: int = SEED, rejects: frozenset[str] = frozenset()) -> list[dict]:
    """Rejected ids are skipped where they would be drawn, so the other draws do not change."""
    rng = random.Random(seed)
    chosen = []
    for fam in FAMILY_ORDER:
        by_style = {s: [c for c in survivors if c["family"] == fam and c["style"] == s] for s in STYLES}
        for s in STYLES:
            rng.shuffle(by_style[s])
        order = list(STYLES)
        rng.shuffle(order)
        picked: list[dict] = []
        while len(picked) < QUOTA[fam] and any(by_style.values()):
            for s in order:
                while by_style[s] and by_style[s][-1]["id"] in rejects:
                    by_style[s].pop()
                if by_style[s] and len(picked) < QUOTA[fam]:
                    picked.append(by_style[s].pop())
        chosen += picked
    return chosen


def redraw(survivors: list[dict], reviewed: list[str], rejects: frozenset[str],
           drops: frozenset[str] = frozenset()) -> tuple[list[dict], list[dict]]:
    """Keep the reviewed lines in place; replace each rejected (or no longer surviving) one.

    The replacement comes from the same cell, in an order fixed by ``Random(f"1209-{cell}")``; if
    the cell has none left, from the family's other cells (``Random(f"1209-{family}")``). Draws
    are per cell and per family, so changing one family never moves another family's lines."""
    by_id = {c["id"]: c for c in survivors}
    taken = {i for i in reviewed if i in by_id and i not in rejects}
    out, log = [], []
    cells = {}
    for c in survivors:
        cells.setdefault(c["cell"], []).append(c)
    for rid in reviewed:
        if rid in taken:
            out.append(by_id[rid])
            continue
        cell = _cell_of(rid)
        fam = cell.split("/")[0]
        if rid in drops:  # rejected with no re-draw: the slot is dropped (coordinator, round 3)
            log.append({"replaced": rid, "by": None, "cell": cell, "how": "dropped", "reason": "coordinator_reject"})
            continue
        pool = sorted((c for c in cells.get(cell, []) if c["id"] not in taken and c["id"] not in rejects), key=lambda c: c["id"])
        random.Random(f"{SEED}-{cell}").shuffle(pool)
        how = "same_cell"
        if not pool:
            pool = sorted((c for c in survivors if c["family"] == fam and c["id"] not in taken and c["id"] not in rejects),
                          key=lambda c: c["id"])
            random.Random(f"{SEED}-{fam}").shuffle(pool)
            how = "same_family"
        if not pool:  # rule 4: a family with too few lines keeps what it has; the report names the shortfall
            log.append({"replaced": rid, "by": None, "cell": cell, "how": "shortfall",
                        "reason": "coordinator_reject" if rid in rejects else "no_longer_survives"})
            continue
        new = pool[0]
        taken.add(new["id"])
        out.append(new)
        log.append({"replaced": rid, "by": new["id"], "cell": cell, "how": how,
                    "reason": "coordinator_reject" if rid in rejects else "no_longer_survives"})
    return out, log


def _cell_of(cand_id: str) -> str:
    """Cell key of a candidate id 'cNN-j' (NN = the cell request index)."""
    req = cell_requests()[int(cand_id[1:].split("-")[0])]
    return req.key


def pick_dev_unseen(patterns: list[SeedPattern], seed: int = SEED) -> list[str]:
    rng = random.Random(seed)
    out = []
    for group in DEV_UNSEEN_GROUPS:
        pool = [p.id for p in patterns if p.family in group]
        if pool:
            out.append(rng.choice(pool))
    return out


def write_seed_file(path: Path, selected: list[dict], joiners: list[str]) -> list[SeedPattern]:
    lines = [
        "# Generated by Qwen/Qwen3-4B-Instruct-2507 (Amendments 2026-12-09, 2026-12-10), selected automatically.",
        "#joiners: " + " | ".join(joiners),
    ]
    lines += [f"{c['family']}\t{c['pattern']}" for c in selected]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    patterns, _ = load_seeds(path)
    return patterns


# ------------------------------------------------------------------------------------------------
# Run


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run(out: Path, receipts: list[list[tuple[str, float]]], model_factory: Callable[[], object],
        summary_path: Path | None = None, batch_size: int = 16, rejects: list[str] = (),
        reviewed: list[str] | None = None, dev_unseen_redraw: list[str] = (),
        reviewed_dev_unseen: list[str] = (), drops: list[str] = (),
        rejects_by_round: dict | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    req_path, rt_path = out / "requests.jsonl", out / "roundtrip.jsonl"  # roundtrip: 2026-12-09, read only
    done = {r["key"]: r["output"] for r in _load_jsonl(req_path)}
    cached_at_start = len(done)
    model = None

    def get_model():
        nonlocal model
        if model is None:
            model = model_factory()
        return model

    def ask(reqs: list[Request]) -> None:
        for req in reqs:
            if req.key in done:
                continue
            text = get_model().chat([list(req.messages)], max_new_tokens=MAX_NEW_TOKENS, sample=True, seed=req.seed)[0]
            done[req.key] = text
            _append(req_path, {"key": req.key, "kind": req.kind, "index": req.index, "seed": req.seed, "output": text})

    # Names
    first_words = item_first_words(receipts)
    name_log: list[dict] = []
    names: list[str] = []
    rounds = 0
    for round_ in range(NAME_ROUNDS):
        rounds = round_ + 1
        reqs = name_requests(round_)
        ask(reqs)
        for req in reqs:
            for raw in parse_name_lines(done[req.key]):
                name = normalize_name(raw)
                v = name_verdict(name, {n.casefold() for n in names}, first_words)
                name_log.append({"request": req.key, "raw": raw, "name": name, "verdict": v})
                if v == "ok":
                    names.append(name)
        if len(names) >= NAMES_MIN:
            break
    names_ok_20261209 = list(names)
    names, name_log_20261210 = filter_names_20261210(names)
    names_all = list(names)
    if len(names) > NAMES_MAX:
        names = sorted(random.Random(SEED).sample(names, NAMES_MAX), key=names_all.index)

    # Joiners and candidates
    ask([joiner_request()])
    joiners_all = parse_joiner_lines(done["joiners"])
    if not joiners_all:
        raise SystemExit("the model gave no usable joiner")
    ask(cell_requests())
    cands = candidates_from(done)
    joiners = joiners_between_names(joiners_all, [c["pattern"] for c in cands
                                                  if c["status"] not in ("invalid", "no_pattern")])
    if not joiners:
        raise SystemExit("no proposed joiner stands between two name slots (Amendment 2026-12-10)")

    # 2026-12-09 round-trip results, kept for information only
    old_rt: Counter[str] = Counter()
    for r in _load_jsonl(rt_path):
        old_rt[r["cand"]] += bool(r["ok"])

    # Fill; all fills must pass the invariants (Amendment 2026-12-10)
    for c in cands:
        if c["status"]:
            continue
        c["roundtrip_k_20261209"] = old_rt[c["id"]]
        fills = fill_candidate(c, joiners, names, receipts)
        if isinstance(fills, str):
            c["status"] = fills
            continue
        c["fills"] = []
        for f in fills:
            ex = f["example"]
            inv = check_invariants(ex.sentence, ex)
            c["fills"].append({**ex.to_json(), "numbers": ex.numbers, "invariants_ok": inv.ok,
                               "invariant_failures": inv.reasons, "rules_agree": rules_agree(ex.sentence, ex)})
        k = sum(f["invariants_ok"] for f in c["fills"])
        c["invariants_k"] = k
        c["status"] = "survivor" if k == N_FILLS else f"invariants_{k}/{N_FILLS}"

    # Select (minus the coordinator's rejects), dev_unseen
    survivors = [c for c in cands if c["status"] == "survivor"]
    unknown = sorted(set(rejects) - {c["id"] for c in cands})
    if unknown:
        raise SystemExit(f"--reject ids that are not candidates: {unknown}")
    redraw_log: list[dict] = []
    if reviewed:
        selected, redraw_log = redraw(survivors, reviewed, frozenset(rejects) | frozenset(drops), frozenset(drops))
    else:
        selected = select(survivors, rejects=frozenset(rejects))
    patterns = write_seed_file(out / "seed_patterns.tsv", selected, joiners)
    for c, p in zip(selected, patterns):
        c["selected"], c["seed_id"] = True, p.id
    for c in cands:
        if c["id"] in rejects:
            c["coordinator_reject"] = True
    dev_unseen = pick_dev_unseen(patterns)
    if reviewed_dev_unseen:  # keep the reviewed dev_unseen lines (by candidate), whatever their new seed ids
        sid_of = {c["id"]: c["seed_id"] for c in selected}
        dev_unseen = [sid_of.get(cid, dev_unseen[gi]) for gi, cid in enumerate(reviewed_dev_unseen)]
    if dev_unseen_redraw:  # the meaning check rejected a dev_unseen line: draw its group again
        for gi, group in enumerate(DEV_UNSEEN_GROUPS):
            if any(_cell_of(cid).split("/")[0] in group for cid in dev_unseen_redraw):
                pool = [p.id for p in patterns if p.family in group]
                key = ",".join(sorted(dev_unseen_redraw))
                dev_unseen[gi] = random.Random(f"{SEED}-dev_unseen-redraw-{key}").choice(pool)
    (out / "names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    with (out / "candidates.jsonl").open("w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (out / "names_raw.jsonl").open("w", encoding="utf-8") as f:
        for r in name_log:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for r in name_log_20261210:
            f.write(json.dumps({**r, "rule": "2026-12-10"}, ensure_ascii=False) + "\n")
    (out / "meaning_check.md").write_text(meaning_check_text(selected, dev_unseen), encoding="utf-8")

    summary = _summary(cands, survivors, selected, name_log, names_ok_20261209, names_all, names, rounds,
                       name_log_20261210, joiners_all, joiners, dev_unseen, model)
    summary["coordinator_rejects"] = len(rejects)
    summary["resume"] = {"cached_requests_at_start": cached_at_start,
                         "note": "cached outputs reused (same per-request seeds); the rest generated in this run"}
    from aitra.provenance import provenance

    config = {"stage": "seedgen", "amendments": ["2026-12-09", "2026-12-10"], "prompt_sha256": prompt_hashes(),
              "per_cell": PER_CELL, "n_fills": N_FILLS, "fill_rule": "all fills pass check_invariants",
              "jaccard_max": JACCARD_MAX, "quota": QUOTA, "pronouns": list(PRONOUNS),
              "max_new_tokens": MAX_NEW_TOKENS, "n_receipts": len(receipts), "batch_size": batch_size,
              "coordinator_rejects": sorted(rejects)}
    summary["provenance"] = provenance(config, SEED)
    manifest = {**summary, "dev_unseen_ids": dev_unseen, "coordinator_rejects": sorted(rejects),
                "reviewed_selection": list(reviewed or []), "redraws": redraw_log, "dropped_slots": list(drops),
                "coordinator_rejects_by_round": rejects_by_round or {},
                "final_lines": [{"seed_id": c["seed_id"], "candidate": c["id"], "family": c["family"]} for c in selected],
                "dev_unseen_redraw_for": list(dev_unseen_redraw),
                "files": ["seed_patterns.tsv", "names.txt", "candidates.jsonl", "names_raw.jsonl", "requests.jsonl",
                          "roundtrip.jsonl", "meaning_check.md"],
                "selected_lines": [{"seed_id": c["seed_id"], "candidate": c["id"], "cell": c["cell"]} for c in selected]}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if summary_path:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def short_label(truth: SplitInstruction) -> str:
    """The short label format of ``label_dsl`` (1-based items), for the coordinator's meaning check only."""
    parts = [f"nguoi={','.join(truth.people)}"]
    for a in truth.assignments:
        if a.units:
            val = ",".join(f"{p}:{u:g}" for p, u in zip(a.people, a.units))
        elif a.weights:
            val = ",".join(f"{p}:{w:g}" for p, w in zip(a.people, a.weights))
        else:
            val = ",".join(a.people)
        parts.append(f"{a.item + 1}={val}")
    if truth.default_people is not None:
        parts.append(f"con_lai={','.join(truth.default_people) or '-'}")
    for t in truth.treats:
        v = t.payer + (f"({','.join(t.covers)})" if t.covers is not None else "")
        v += f"[{','.join(str(i + 1) for i in t.items)}]" if t.items is not None else ""
        parts.append(f"bao={v}")
    return "; ".join(parts)


def meaning_check_text(selected: list[dict], dev_unseen: list[str]) -> str:
    lines = ["# Seed lines for the coordinator's meaning check (Amendment 2026-12-10)", "",
             "Accept or reject each line for meaning and format only; edit nothing. Phuoc must not see this file.",
             "Units in labels (P:2) are absolute counts out of the line's quantity; con_lai = who shares the rest.", ""]
    for c in selected:
        f = c["fills"][0]
        truth = SplitInstruction.model_validate(f["truth"])
        items = "; ".join(f"{i + 1}. {n} x{q:g}" for i, (n, q) in enumerate(zip(f["items"], f["quantities"])))
        tag = " (dev_unseen)" if c["seed_id"] in dev_unseen else ""
        lines += [f"## {c['seed_id']} — {c['family']} / style {c['style']} — candidate {c['id']}{tag}",
                  f"- line: `{c['pattern']}`", f"- items: {items}", f"- example: {f['sentence']}",
                  f"- label: `{short_label(truth)}`", ""]
    return "\n".join(lines)


def _summary(cands, survivors, selected, name_log, names_ok_20261209, names_all, names, rounds, name_log_20261210,
             joiners_all, joiners, dev_unseen, model) -> dict:
    """Counts only: no pattern text, no names, no joiners (they are training wording)."""
    per_family = {}
    for fam in FAMILY_ORDER:
        fc = [c for c in cands if c["family"] == fam]
        per_family[fam] = {"candidates": len(fc), "survivors": sum(c["status"] == "survivor" for c in fc),
                           "selected": sum(c.get("selected", False) for c in fc),
                           "styles_selected": dict(Counter(c["style"] for c in fc if c.get("selected")))}
    per_cell = {}
    for req in cell_requests():
        cc = [c for c in cands if c["cell"] == req.key]
        per_cell[req.key] = {"candidates": len(cc), "survivors": sum(c["status"] == "survivor" for c in cc)}
    fills = [f for c in cands for f in c.get("fills", [])]
    return {
        "candidates": len(cands),
        "survivors": len(survivors),
        "selected": len(selected),
        "drop_reasons": dict(Counter(c["status"] for c in cands if c["status"] != "survivor")),
        "per_family": per_family,
        "per_cell": per_cell,
        "fills": {"n": len(fills), "invariants_ok": sum(f["invariants_ok"] for f in fills),
                  "rules_agree": sum(f["rules_agree"] for f in fills)},
        "roundtrip_20261209_info_only": dict(Counter(c.get("roundtrip_k_20261209") for c in cands
                                                     if "roundtrip_k_20261209" in c)),
        "names": {"raw": len(name_log), "ok_20261209": len(names_ok_20261209), "ok_20261210": len(names_all),
                  "kept": len(names), "rounds": rounds,
                  "dropped": dict(Counter(r["verdict"].split(":")[0] for r in name_log if r["verdict"] != "ok")),
                  "dropped_20261210": dict(Counter(r["verdict"].split(":")[0] for r in name_log_20261210))},
        "joiners": {"proposed": len(joiners_all), "kept": len(joiners)},
        "dev_unseen": len(dev_unseen),
        "gpu": model.stats() if model is not None and hasattr(model, "stats") else None,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--receipts", type=Path, required=True, help="S2 v1 folder (labels/ + splits/train.txt)")
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--reject", default="", help="comma-separated candidate ids the coordinator rejected")
    ap.add_argument("--reviewed", type=Path, help="manifest of the selection the coordinator reviewed: keep its "
                    "accepted lines in place, re-draw only the rejected ones")
    ap.add_argument("--dev-unseen-redraw", default="", help="rejected candidate ids that were dev_unseen")
    ap.add_argument("--drop", default="", help="rejected candidate ids whose slot is dropped, not re-drawn")
    ap.add_argument("--rejects-by-round", type=Path, help="JSON {round: [candidate ids]} for the manifest")
    args = ap.parse_args(argv)
    rejects = [x.strip() for x in args.reject.split(",") if x.strip()]
    rm = json.loads(args.reviewed.read_text(encoding="utf-8")) if args.reviewed else None
    reviewed = [x["candidate"] for x in rm["selected_lines"]] if rm else None
    cand_of = {x["seed_id"]: x["candidate"] for x in rm["selected_lines"]} if rm else {}
    reviewed_du = [cand_of[sid] for sid in rm["dev_unseen_ids"]] if rm else []
    du_redraw = [x.strip() for x in args.dev_unseen_redraw.split(",") if x.strip()]

    train_ids = set((args.receipts / "splits" / "train.txt").read_text(encoding="utf-8").split())
    receipts = load_receipt_item_lists(args.receipts / "labels", ids=train_ids)
    receipts = [r for r in receipts if len(r) >= 2]

    def factory():
        import torch

        from aitra.data.splits.qwen import QwenChat

        free, _ = torch.cuda.mem_get_info()
        if free < 4.6 * 2**30:
            raise SystemExit(f"only {free / 2**30:.2f} GiB free on the GPU: another job is running")
        return QwenChat(batch_size=args.batch_size)

    drops = [x.strip() for x in args.drop.split(",") if x.strip()]
    by_round = json.loads(args.rejects_by_round.read_text(encoding="utf-8")) if args.rejects_by_round else None
    m = run(args.out, receipts, factory, args.summary, args.batch_size, rejects + drops, reviewed, du_redraw, reviewed_du,
            drops, by_round)
    print(json.dumps({k: m[k] for k in ("candidates", "survivors", "selected", "drop_reasons", "names", "joiners",
                                        "dev_unseen_ids", "gpu")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
