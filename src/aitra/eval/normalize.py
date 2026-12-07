"""Text normalization used by the matching rules in ADR-0003 section 7."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")


def norm_name(s: str) -> str:
    """N(s): NFC, casefold, non letter/digit -> space, collapse whitespace. Diacritics kept."""
    s = unicodedata.normalize("NFC", s).casefold()
    s = "".join(ch if unicodedata.category(ch)[0] in "LN" else " " for ch in s)
    return _WS.sub(" ", s).strip()


def norm_name_nodiac(s: str) -> str:
    """ND(s): N(s) with combining marks removed and đ -> d."""
    s = unicodedata.normalize("NFD", norm_name(s))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", s.replace("đ", "d"))


def norm_person(s: str) -> str:
    """P(s): NFC, casefold, collapse whitespace. Diacritics and punctuation kept."""
    return _WS.sub(" ", unicodedata.normalize("NFC", s).casefold()).strip()
