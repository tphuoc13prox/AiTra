"""Fixed output step: the speaker is written ``Tôi`` (ADR-0003 section 7; parser-ft-plan.md, 2026-12-14b).

Applied to every LLM parser output (fine-tuned, zero-shot, app) after it parsed as a valid
``SplitInstruction``. It never turns an invalid output into a valid one and never reads the sentence.
"""

from __future__ import annotations

import unicodedata

from aitra.schema import SplitInstruction

SPEAKER = "Tôi"
SPEAKER_WORDS = frozenset({"tui", "mình", "tôi"})  # whole name, any case; nothing else is mapped


def is_speaker_word(name: str) -> bool:
    return unicodedata.normalize("NFC", name).strip().casefold() in SPEAKER_WORDS


def _merge(names: list[str], values: list[float] | None = None) -> tuple[list[str], list[float] | None]:
    """Map one list. If mapped names collide, the first place stays and weights/units are added up."""
    out, vals = [], []
    at: int | None = None
    for k, name in enumerate(names):
        v = values[k] if values is not None else 0.0
        if not is_speaker_word(name):
            out.append(name)
            vals.append(v)
        elif at is None:
            at = len(out)
            out.append(SPEAKER)
            vals.append(v)
        else:
            vals[at] += v
    return out, vals if values is not None else None


def write_speaker(instr: SplitInstruction) -> SplitInstruction:
    """``instr`` with a person named exactly "tui", "mình" or "tôi" renamed to ``Tôi``. Unchanged (the same
    object) when no name needs it, so an output without such a name is exactly what the model gave."""
    if not any(is_speaker_word(p) and p != SPEAKER for p in instr.people):
        return instr
    d = instr.model_dump()
    d["people"], _ = _merge(d["people"])
    for a in d["assignments"]:
        key = "weights" if a["weights"] is not None else "units"
        a["people"], a[key] = _merge(a["people"], a[key])
    if d["default_people"] is not None:
        d["default_people"], _ = _merge(d["default_people"])
    for t in d["treats"]:
        t["payer"] = SPEAKER if is_speaker_word(t["payer"]) else t["payer"]
        if t["covers"] is not None:
            t["covers"], _ = _merge(t["covers"])
    return SplitInstruction.model_validate(d)
