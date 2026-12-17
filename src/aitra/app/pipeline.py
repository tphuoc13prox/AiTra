"""Photo -> receipt -> instruction, trying each engine of a chain until one gives a valid answer.

Fallback policy (docs/app-pipeline.md):

- Reader: an engine that raises, or returns something that is not a valid ``Receipt``, hands over
  to the next reader in ``AITRA_READER`` (e.g. ``vlm,ocr``). A receipt that *fails the
  consistency check* is not replaced: the user fixes it in the fix-a-line flow. ``review`` says how
  bad it is: ``ok``, ``fix_one`` (one suggested edit makes it consistent) or ``check_lines``.
- Parser: an engine that raises, returns invalid JSON / not a ``SplitInstruction``, or an
  instruction that does not fit the receipt (item out of range, assigned twice, units over the
  quantity) hands over to the next parser; the keyword rules are always last.

Every outcome names the engine that answered and lists each attempt with its latency.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from aitra.app.interfaces import Engines, ParseError, ReadError
from aitra.app.models import Engine, ModelLoadError, is_gpu_oom
from aitra.app.repair import repair_receipt
from aitra.calc import SplitError, item_matrix
from aitra.check import CheckResult
from aitra.schema import Receipt, SplitInstruction

log = logging.getLogger("aitra.app")

Review = Literal["ok", "fix_one", "check_lines"]


class Attempt(BaseModel):
    engine: str
    ok: bool
    load_ms: float = 0.0
    run_ms: float = 0.0
    error: str | None = None
    unloaded: list[str] = []
    # The engine's output was refused by the strict parse and read after a repair (aitra.app.repair):
    # still this engine's answer, not a fallback. ``note`` says what was repaired.
    repaired: bool = False
    note: str | None = None


class Outcome(BaseModel):
    engine: str
    attempts: list[Attempt]

    @property
    def total_ms(self) -> float:
        return round(sum(a.load_ms + a.run_ms for a in self.attempts), 1)

    @property
    def load_ms(self) -> float:
        return round(sum(a.load_ms for a in self.attempts), 1)


class ReadOutcome(Outcome):
    receipt: Receipt


class ParseOutcome(Outcome):
    instruction: SplitInstruction


def review(check: CheckResult) -> Review:
    if check.ok:
        return "ok"
    if check.suspects and check.suspects[0].full_fix:
        return "fix_one"
    return "check_lines"


def _coerce(value: Any, model: type[BaseModel]) -> BaseModel:
    """Accept the model itself, a dict or a JSON string; anything else is invalid output."""
    if isinstance(value, model):
        return value
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, BaseModel):
        value = value.model_dump()
    if not isinstance(value, dict):
        raise TypeError(f"engine returned {type(value).__name__}, not {model.__name__}")
    return model.model_validate(value)


def _short_error(e: BaseException) -> str:
    if isinstance(e, ValidationError):
        return f"invalid output: {e.errors()[0]['msg']}"
    if isinstance(e, json.JSONDecodeError):
        return "invalid JSON"
    msg = str(e).splitlines()[0] if str(e) else ""
    return f"{type(e).__name__}: {msg}"[:400]


def _run_chain(engines: Engines, chain: list[Engine], args: tuple, accept,
               rescue=None) -> tuple[Any, list[Attempt], list[BaseException]]:
    """Each engine in turn until one answers. ``rescue(error)`` may still turn a failure into an answer
    (value, note), before the next engine is tried."""
    attempts: list[Attempt] = []
    errors: list[BaseException] = []
    for eng in chain:
        att = Attempt(engine=eng.name, ok=False)
        t0 = time.perf_counter()
        try:
            try:
                out, t = engines.models.call(eng, *args)
                att.load_ms, att.run_ms, att.unloaded = t.load_ms, t.run_ms, t.unloaded
                value = accept(out)
            except Exception as e:  # noqa: BLE001
                saved = rescue(e) if rescue else None
                if saved is None:
                    raise
                value, att.note = saved
                att.repaired = True
                if not att.run_ms:  # the engine raised, so its timing did not come back
                    att.run_ms = round((time.perf_counter() - t0) * 1000, 1)
                log.warning("engine %s: output repaired (%s)", eng.name, att.note)
        except Exception as e:  # noqa: BLE001 - any engine failure moves to the next engine
            if not isinstance(e, (ReadError, ParseError, SplitError, ModelLoadError, ValidationError,
                                  json.JSONDecodeError, TypeError)):
                log.exception("engine %s failed", eng.name)
            att.error = _short_error(e)
            attempts.append(att)
            errors.append(e)
            continue
        att.ok = True
        attempts.append(att)
        return value, attempts, errors
    return None, attempts, errors


def _repair_read(e: BaseException) -> tuple[Receipt, str] | None:
    """A reader output that is almost a Receipt (aitra.reader.infer.ReaderError carries it as ``raw``)."""
    raw = getattr(e, "raw", None)
    if not isinstance(raw, str):
        return None
    fixed = repair_receipt(raw)
    if fixed is None:
        return None
    receipt, notes = fixed
    return receipt, "Đã sửa kết quả đọc: " + (", ".join(notes) if notes else "định dạng")


def read(engines: Engines, image_path: Path) -> ReadOutcome:
    receipt, attempts, errors = _run_chain(engines, engines.readers, (image_path,), lambda out: _coerce(out, Receipt),
                                           rescue=_repair_read)
    if receipt is None:
        user = [e for e in errors if isinstance(e, ReadError)]
        if user:
            raise ReadError(str(user[-1]))
        if any(type(e).__name__ == "UnidentifiedImageError" for e in errors):  # PIL; HEIC needs an extra package
            raise ReadError("Không mở được file ảnh này (có thể là HEIC của iPhone). Hãy chụp thẳng trong app, hoặc chọn ảnh JPG/PNG.")
        if any(is_gpu_oom(e) for e in errors):  # another photo would not help
            raise ReadError("Máy đang thiếu bộ nhớ GPU nên chưa đọc được. Đóng bớt ứng dụng nặng rồi thử lại, hoặc nhập tay.")
        if any(isinstance(e, ModelLoadError) for e in errors):
            raise ReadError("Chưa nạp được model đọc hóa đơn nên chưa đọc được ảnh. Hãy nhập tay, hoặc mở lại app trên laptop.")
        raise ReadError("Không đọc được hóa đơn. Hãy chụp lại ảnh rõ hơn.")
    return ReadOutcome(engine=attempts[-1].engine, attempts=attempts, receipt=receipt)


def parse(engines: Engines, sentence: str, receipt: Receipt) -> ParseOutcome:
    def accept(out: Any) -> SplitInstruction:
        instr = _coerce(out, SplitInstruction)
        item_matrix(receipt, instr)  # raises SplitError if it does not fit this receipt
        return instr

    instruction, attempts, errors = _run_chain(engines, engines.parsers, (sentence, receipt.items), accept)
    if instruction is None:
        last = errors[-1]
        if isinstance(last, ParseError):
            raise ParseError(str(last))
        if isinstance(last, SplitError):
            raise ParseError(f"Không chia được: {last}")
        user = [e for e in errors if isinstance(e, ParseError)]
        raise ParseError(str(user[-1]) if user else "Không hiểu câu chia tiền.")
    return ParseOutcome(engine=attempts[-1].engine, attempts=attempts, instruction=instruction)
