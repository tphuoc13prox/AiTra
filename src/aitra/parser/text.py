"""Vietnamese text helpers shared by the rule parser, the generator filter and the label tools."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def fold(text: str) -> str:
    """Lowercase, strip diacritics (đ → d). 'Phở Bò' → 'pho bo'."""
    decomposed = unicodedata.normalize("NFD", nfc(text).lower())
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return stripped.replace("đ", "d")


def has_diacritics(text: str) -> bool:
    return fold(text) != nfc(text).lower()


def norm_name(name: str) -> str:
    """Key used to compare person names: NFC, casefolded, inner whitespace collapsed."""
    return " ".join(nfc(name).casefold().split())


@dataclass(frozen=True)
class Token:
    text: str  # as written (NFC)
    lower: str  # lowercase, diacritics kept
    folded: str  # lowercase, diacritics stripped

    @property
    def is_word(self) -> bool:
        return self.text[:1].isalnum()

    @property
    def is_capitalized(self) -> bool:
        return self.text[:1].isupper()

    @property
    def is_number(self) -> bool:
        return self.text.isdigit()


def tokenize(text: str) -> list[Token]:
    out = []
    for m in _TOKEN_RE.finditer(nfc(text)):
        t = m.group(0)
        out.append(Token(t, t.lower(), fold(t)))
    return out


def tokens_equal(sentence_tok: Token, ref_lower: str, sentence_accented: bool) -> bool:
    """Accent-aware equality.

    If the sentence is typed with diacritics and the reference has them too, require the
    accented forms to match ('trả' ≠ 'trà', 'Nam' ≠ 'nấm'). Otherwise compare folded forms,
    because receipts are often printed without diacritics and people type without them.
    """
    if fold(ref_lower) != sentence_tok.folded:
        return False
    if sentence_accented and has_diacritics(ref_lower):
        return sentence_tok.lower == ref_lower
    return True
