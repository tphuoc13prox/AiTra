"""Model input/output formats for the LLM parser (zero-shot baseline, round-trip check, fine-tune).

``format_input`` is purely structural (field labels, numbered items, the sentence): it is what
the fine-tuned model sees, so no prose written by Claude ends up in training inputs.
``zero_shot_messages`` adds an instruction for the untuned model; it is a prompt, not training
data, and is used only for the zero-shot baseline and the generator's round-trip check.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from pydantic import ValidationError

from aitra.schema import LineItem, SplitInstruction


def _names(items: Sequence[str | LineItem]) -> list[str]:
    return [it.name if isinstance(it, LineItem) else str(it) for it in items]


def format_input(sentence: str, items: Sequence[str | LineItem]) -> str:
    lines = ["Món:"]
    lines += [f"{i}. {n}" for i, n in enumerate(_names(items))]
    lines += ["Câu:", sentence.strip()]
    return "\n".join(lines)


def target_json(instr: SplitInstruction) -> str:
    """Compact, deterministic JSON target for training (no schema_version, no nulls)."""
    d = instr.model_dump(exclude={"schema_version"}, exclude_none=True)
    for a in d.get("assignments", []):
        if a.get("weights") is not None:
            a["weights"] = [int(w) if float(w).is_integer() else w for w in a["weights"]]
    if not d.get("assignments"):
        d.pop("assignments", None)
    if not d.get("treats"):
        d.pop("treats", None)
    return json.dumps(d, ensure_ascii=False, separators=(",", ":"))


ZERO_SHOT_INSTRUCTION = """You split a Vietnamese restaurant bill. Read the numbered receipt items and the sentence, then output ONLY one JSON object:
{"people": [names as written in the sentence],
 "assignments": [{"item": <item number>, "people": [...], "weights": [...] or omit}],
 "default_people": [who shares items nobody mentions] or omit for everyone,
 "treats": [{"payer": name, "covers": [names] or omit for everyone, "items": [item numbers] or omit for all}]}
Rules: refer to items by their number. Use weights only for unequal quantities (e.g. 2 beers vs 1). "X bao"/"X trả hết" = X pays for everyone; "X bao nước/drink" = X pays for the drinks; "X trả phần Y" = X pays Y's share. "còn lại"/"the rest" sets default_people. Do no arithmetic."""


def zero_shot_messages(sentence: str, items: Sequence[str | LineItem]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ZERO_SHOT_INSTRUCTION},
        {"role": "user", "content": format_input(sentence, items)},
    ]


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_output(text: str, n_items: int) -> SplitInstruction | None:
    """First JSON object in the model output → SplitInstruction, or None if invalid."""
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        instr = SplitInstruction.model_validate(json.loads(m.group(0)))
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None
    if any(a.item >= n_items for a in instr.assignments):
        return None
    if any(i >= n_items for t in instr.treats for i in (t.items or [])):
        return None
    return instr
