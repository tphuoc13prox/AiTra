"""FastAPI app: photo -> receipt -> consistency check (fix a line) -> sentence -> per-person amounts.

Run with ``python -m aitra.app`` (see ``aitra.app.__main__``). Endpoints:

- ``GET  /``                      the mobile web page
- ``GET  /api/health``            the reader / parser chains and which models are loaded
- ``POST /api/read``              multipart ``image`` -> ``{receipt, check, review, engine, attempts, timings_ms}``
- ``GET  /api/demo``              demo bills (no photo needed)
- ``GET  /api/demo/{name}``       ``{receipt, check, review}`` for a demo bill
- ``POST /api/check``             ``Receipt`` JSON -> ``CheckResult`` (after the user edits a line)
- ``POST /api/split``             ``{receipt, sentence}`` -> ``{instruction, result, check, engine, attempts, timings_ms}``

Engines are chosen by ``AITRA_READER`` / ``AITRA_PARSER`` (``aitra.app.interfaces``) and fall back
along their chain (``aitra.app.pipeline``). ``timings_ms`` per step: read/parse include model
load time on first use, which is also given apart as ``load``.
Uploaded photos are written to a temporary file for the reader and deleted right after.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from aitra.app import pipeline
from aitra.app.interfaces import Engines, ParseError, ReadError, engines_from_env
from aitra.app.pipeline import Attempt, Review
from aitra.app.stubs import DEMO_RECEIPTS
from aitra.calc import SplitError, split
from aitra.check import CheckResult, check
from aitra.schema import Receipt, SplitInstruction, SplitResult

STATIC = Path(__file__).parent / "static"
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
    sentence: str = Field(min_length=1, max_length=1000)


class SplitResponse(BaseModel):
    instruction: SplitInstruction
    result: SplitResult
    check: CheckResult
    engine: str
    attempts: list[Attempt]
    timings_ms: dict[str, float]


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def create_app(engines: Engines | None = None) -> FastAPI:
    engines = engines or engines_from_env()
    app = FastAPI(title="AiTra", docs_url="/api/docs", redoc_url=None)
    app.state.engines = engines

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8")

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
        data = image.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Ảnh quá lớn (tối đa 15 MB).")
        if not data:
            raise HTTPException(422, "Chưa có ảnh.")
        suffix = Path(image.filename or "").suffix.lower()
        suffix = suffix if suffix in IMAGE_SUFFIXES else ".jpg"
        tmp = tempfile.NamedTemporaryFile(prefix="aitra-", suffix=suffix, delete=False)
        try:
            tmp.write(data)
            tmp.close()
            try:
                out = pipeline.read(engines, Path(tmp.name))
            except ReadError as e:
                raise HTTPException(422, str(e)) from e
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        t0 = time.perf_counter()
        c = check(out.receipt)
        return ReadResponse(receipt=out.receipt, check=c, review=pipeline.review(c), engine=out.engine,
                            attempts=out.attempts,
                            timings_ms={"read": out.total_ms, "load": out.load_ms, "check": _ms(t0)})

    @app.post("/api/check")
    def recheck(receipt: Receipt) -> CheckResult:
        return check(receipt)

    @app.post("/api/split")
    def do_split(req: SplitRequest) -> SplitResponse:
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
            check=check(req.receipt),
            engine=out.engine,
            attempts=out.attempts,
            timings_ms={"parse": out.total_ms, "load": out.load_ms, "calc": t_calc},
        )

    return app
