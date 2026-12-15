"""FastAPI app: photo -> receipt -> consistency check (fix a line) -> sentence -> per-person amounts.

Run with ``python -m aitra.app`` (see ``aitra.app.__main__``). Endpoints:

- ``GET  /``                      the mobile web page
- ``GET  /api/health``            the reader / parser chains and each engine's ``state``
                                (``idle``, ``loading``, ``ready``, ``failed``)
- ``POST /api/read``              multipart ``image`` -> ``{receipt, check, review, engine, attempts, timings_ms}``
- ``POST /api/jobs/read``, ``POST /api/jobs/split``  the same two, as a job: ``{id, state, seconds}`` at once
- ``GET  /api/jobs/{id}``         ``state`` ``running`` or ``done``, then ``status`` and ``body`` of the endpoint above;
  404 when the job is unknown (app restarted, or too old). See ``aitra.app.jobs``.
- ``GET  /api/demo``              demo bills (no photo needed)
- ``GET  /api/demo/{name}``       ``{receipt, check, review}`` for a demo bill
- ``POST /api/check``             ``Receipt`` JSON -> ``CheckResult`` (after the user edits a line)
- ``POST /api/split``             ``{receipt, sentence}`` -> ``{instruction, result, check, engine, attempts, timings_ms}``;
  409 with the check when the receipt does not add up, unless ``accept_mismatch`` is true.
  ``{receipt, instruction}`` skips the parser: the page sends the assignment the user corrected.
- ``POST /api/ledger``            several split bills, payments, transfers -> balances and settle-up
  (``aitra.ledger``). Stateless: the page keeps the session and sends all of it each time.

Engines are chosen by ``AITRA_READER`` / ``AITRA_PARSER`` (``aitra.app.interfaces``) and fall back
along their chain (``aitra.app.pipeline``). ``timings_ms`` per step: read/parse include model
load time on first use, which is also given apart as ``load``.
Uploaded photos are written to a temporary file for the reader and deleted right after, or when the
app stops.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, model_validator

from aitra.app import pipeline
from aitra.app.interfaces import FALLBACK_PARSER, PARSER_ALIASES, Engines, ParseError, ReadError, engines_from_env
from aitra.app.jobs import Job, Jobs, TooManyJobs
from aitra.app.names import NameCheck, check_names
from aitra.app.pipeline import Attempt, Review
from aitra.app.stubs import DEMO_RECEIPTS
from aitra.calc import SplitError, split
from aitra.check import CheckResult, check
from aitra.ledger import Bill, LedgerError, LedgerResult, Payment, Transfer, compute
from aitra.schema import Receipt, SplitInstruction, SplitResult

STATIC = Path(__file__).parent / "static"
NO_CACHE = {"Cache-Control": "no-cache"}  # revalidate, so a phone never runs an old script
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp"}


class ReadResponse(BaseModel):
    receipt: Receipt
    check: CheckResult
    review: Review
    engine: str | None = None
    attempts: list[Attempt] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


class SplitRequest(BaseModel):
    receipt: Receipt
    sentence: str | None = Field(None, min_length=1, max_length=1000)
    instruction: SplitInstruction | None = Field(None, description="Corrected by the user; no parser runs.")
    accept_mismatch: bool = Field(False, description="Split on the printed total although the check fails.")

    @model_validator(mode="after")
    def _one_source(self) -> "SplitRequest":
        if (self.sentence is None) == (self.instruction is None):
            raise ValueError("give either sentence or instruction")
        return self


class SplitResponse(BaseModel):
    instruction: SplitInstruction
    result: SplitResult
    check: CheckResult
    engine: str = Field(description="The parser that answered, or 'user' for a corrected instruction.")
    by_rules: bool = Field(False, description="The keyword rules answered, not a model.")
    names: NameCheck = Field(default_factory=NameCheck)
    attempts: list[Attempt]
    timings_ms: dict[str, float]


class JobView(BaseModel):
    id: str
    state: Literal["running", "done"]
    seconds: float = Field(description="Since the work was sent.")
    status: int | None = None
    body: dict | None = None


class LedgerBillIn(BaseModel):
    label: str = Field(max_length=200)
    receipt: Receipt
    instruction: SplitInstruction = Field(description="As returned by /api/split; the split is recomputed here.")
    payments: list[Payment] = Field(default_factory=list)


class LedgerRequest(BaseModel):
    bills: list[LedgerBillIn] = Field(default_factory=list, max_length=100)
    transfers: list[Transfer] = Field(default_factory=list)
    merges: dict[str, str] = Field(default_factory=dict, description="{name: name it is merged into}")


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _as_job(endpoint: Callable[[], BaseModel | JSONResponse]) -> tuple[int, dict, bool]:
    """Run an endpoint's work inside a job and keep the answer it would have sent."""
    try:
        out = endpoint()
    except HTTPException as e:
        return e.status_code, {"detail": e.detail}, False
    if isinstance(out, JSONResponse):
        return out.status_code, json.loads(out.body), False
    # An answer from a fallback is not reused: sending again may reach the model this time.
    return 200, out.model_dump(mode="json"), all(a.ok for a in out.attempts)  # type: ignore[attr-defined]


def create_app(engines: Engines | None = None, jobs: Jobs | None = None) -> FastAPI:
    engines = engines or engines_from_env()
    jobs = jobs or Jobs()
    photos: set[Path] = set()  # temporary files of uploads being read

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        engines.start_loading()  # in the background; does nothing unless a real model is configured
        yield
        for p in list(photos):  # a job cut off by the shutdown cannot delete its own
            try:
                p.unlink(missing_ok=True)
            except OSError:  # still open in the reader
                pass

    app = FastAPI(title="AiTra", docs_url="/api/docs", redoc_url=None, lifespan=lifespan)
    app.state.engines = engines

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8", headers=NO_CACHE)

    @app.get("/app.js", include_in_schema=False)
    def script() -> FileResponse:
        return FileResponse(STATIC / "app.js", media_type="text/javascript; charset=utf-8", headers=NO_CACHE)

    @app.get("/api/health")
    def health() -> dict:
        return {
            "ok": True,
            "reader": engines.reader_name,
            "parser": engines.parser_name,
            "readers": [e.status() for e in engines.readers],
            "parsers": [e.status() for e in engines.parsers],
            "models": engines.models.status(),
        }

    @app.get("/api/demo")
    def demo_list() -> list[dict]:
        return [{"name": k, "label": label} for k, (label, _) in DEMO_RECEIPTS.items()]

    @app.get("/api/demo/{name}")
    def demo(name: str) -> ReadResponse:
        if name not in DEMO_RECEIPTS:
            raise HTTPException(404, "Không có hóa đơn mẫu này.")
        receipt = DEMO_RECEIPTS[name][1]
        c = check(receipt)
        return ReadResponse(receipt=receipt, check=c, review=pipeline.review(c))

    # Plain ``def`` endpoints run in FastAPI's thread pool, so a slow model does not block the
    # event loop; ModelManager serialises model calls (one GPU job at a time).
    @app.post("/api/read")
    def read(image: UploadFile = File(...)) -> ReadResponse:
        return read_photo(*photo_bytes(image))

    def photo_bytes(image: UploadFile) -> tuple[bytes, str]:
        data = image.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Ảnh quá lớn (tối đa 15 MB).")
        if not data:
            raise HTTPException(422, "Chưa có ảnh.")
        suffix = Path(image.filename or "").suffix.lower()
        return data, suffix if suffix in IMAGE_SUFFIXES else ".jpg"

    def read_photo(data: bytes, suffix: str) -> ReadResponse:
        tmp = tempfile.NamedTemporaryFile(prefix="aitra-", suffix=suffix, delete=False)
        photos.add(Path(tmp.name))
        try:
            tmp.write(data)
            tmp.close()
            try:
                out = pipeline.read(engines, Path(tmp.name))
            except ReadError as e:
                raise HTTPException(422, str(e)) from e
        finally:
            Path(tmp.name).unlink(missing_ok=True)
            photos.discard(Path(tmp.name))
        t0 = time.perf_counter()
        c = check(out.receipt)
        return ReadResponse(receipt=out.receipt, check=c, review=pipeline.review(c), engine=out.engine,
                            attempts=out.attempts,
                            timings_ms={"read": out.total_ms, "load": out.load_ms, "check": _ms(t0)})

    def start(key: bytes, endpoint: Callable[[], BaseModel | JSONResponse]) -> Job:
        try:
            job = jobs.submit(hashlib.sha256(key).hexdigest(), lambda: _as_job(endpoint))
        except TooManyJobs:
            raise HTTPException(503, "Laptop đang bận với các ảnh khác. Đợi một chút rồi thử lại.") from None
        job.done.wait(0.3)  # the rules answer at once: no need to ask again
        return job

    @app.post("/api/jobs/read")
    def start_read(image: UploadFile = File(...)) -> JobView:
        data, suffix = photo_bytes(image)
        return JobView(**start(b"read:" + data, lambda: read_photo(data, suffix)).view())

    @app.post("/api/jobs/split")
    def start_split(req: SplitRequest) -> JobView:
        return JobView(**start(b"split:" + req.model_dump_json().encode(), lambda: do_split(req)).view())

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str, response: Response) -> JobView:
        response.headers["Cache-Control"] = "no-store"
        found = jobs.get(job_id)
        if found is None:
            raise HTTPException(404, "Kết quả này không còn trên laptop.")
        return JobView(**found.view())

    @app.post("/api/check")
    def recheck(receipt: Receipt) -> CheckResult:
        return check(receipt)

    @app.post("/api/split", response_model=SplitResponse)
    def do_split(req: SplitRequest) -> SplitResponse | JSONResponse:
        checked = check(req.receipt)
        if not checked.ok and not req.accept_mismatch:
            return JSONResponse({"detail": "Hóa đơn chưa khớp.", "check": checked.model_dump(mode="json")}, 409)
        if req.instruction is not None:
            out = pipeline.ParseOutcome(engine="user", attempts=[], instruction=req.instruction)
        else:
            try:
                out = pipeline.parse(engines, req.sentence, req.receipt)
            except ParseError as e:
                raise HTTPException(422, str(e)) from e
        t0 = time.perf_counter()
        try:
            result = split(req.receipt, out.instruction)  # ADR-0005: default (largest remainder) only
        except SplitError as e:
            raise HTTPException(422, f"Không chia được: {e}") from e
        t_calc = _ms(t0)
        return SplitResponse(
            instruction=out.instruction,
            result=result,
            check=checked,
            engine=out.engine,
            by_rules=out.engine in (FALLBACK_PARSER, PARSER_ALIASES[FALLBACK_PARSER]),
            names=check_names(req.sentence, out.instruction, [i.name for i in req.receipt.items])
            if req.sentence else NameCheck(),
            attempts=out.attempts,
            timings_ms={"parse": out.total_ms, "load": out.load_ms, "calc": t_calc},
        )

    @app.post("/api/ledger")
    def ledger(req: LedgerRequest) -> LedgerResult:
        bills = []
        for b in req.bills:
            try:
                shares = {s.person: s.amount for s in split(b.receipt, b.instruction).shares}
            except SplitError as e:
                raise HTTPException(422, f"Không chia được “{b.label}”: {e}") from e
            bills.append(Bill(label=b.label, total=b.receipt.total, shares=shares, payments=b.payments))
        try:
            return compute(bills, req.transfers, req.merges)
        except LedgerError as e:
            raise HTTPException(422, f"Không tính được sổ: {e}") from e

    return app
