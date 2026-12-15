"""Local labeling tool: receipt photo -> Receipt JSON + split sentence -> SplitInstruction JSON.

Standard library HTTP server plus one HTML page; validation uses the pydantic models in
``aitra.schema``. Binds to 127.0.0.1 only. Labels are written as ``<labels>/<stem>.json``
(format ``aitra-label/1``, see ``aitra.eval.labels``).

    # from the worktree root (or double-click tools/labeler/labeler.bat)
    PYTHONPATH=src python tools/labeler/server.py                       # real receipts (Phuoc)
    PYTHONPATH=src python tools/labeler/server.py --images X --labels Y --drafts Z --receipt-only  # S2

Label files that are listed in a committed test-set manifest (results/test-set/*.json) are
read-only here: after hashing, labels change only through an ADR-0003 amendment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))  # works without PYTHONPATH too

from pydantic import ValidationError  # noqa: E402

from aitra.eval.labels import (  # noqa: E402
    AI_CHECKED, E2E_DRAW, IMAGE_EXTS, LABEL_FORMAT, LabelRecord, read_sentence_origins, sentence_origin)
from aitra.paths import REAL_DIR, RESULTS_DIR  # noqa: E402
from aitra.schema import Receipt  # noqa: E402

UNSUPPORTED_EXTS = (".heic", ".heif", ".tif", ".tiff", ".bmp", ".gif")
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


class Store:
    """Image/label folders, draft lookup and the hashed-file lock."""

    def __init__(self, images: Path, labels: Path, drafts: Path | None, manifest_dir: Path | None):
        self.images, self.labels, self.drafts = Path(images), Path(labels), drafts and Path(drafts)
        self.manifest_dir = manifest_dir

    # -- listing --------------------------------------------------------------------------------
    def image_files(self) -> tuple[dict[str, Path], list[str], list[str]]:
        """stem -> image path, unsupported file names, duplicate stems."""
        found: dict[str, Path] = {}
        unsupported, dupes = [], []
        if not self.images.is_dir():
            return found, unsupported, dupes
        for p in sorted(self.images.iterdir()):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext in IMAGE_EXTS:
                if p.stem in found:
                    dupes.append(p.stem)
                else:
                    found[p.stem] = p
            elif ext in UNSUPPORTED_EXTS:
                unsupported.append(p.name)
        return found, unsupported, dupes

    def frozen(self) -> set[Path]:
        """Label files listed in any committed manifest."""
        out: set[Path] = set()
        if not self.manifest_dir or not Path(self.manifest_dir).is_dir():
            return out
        for m in Path(self.manifest_dir).glob("manifest-*.json"):
            try:
                data = json.loads(m.read_text(encoding="utf-8"))
                root = Path(data["root"])
                out |= {(root / e["path"]).resolve() for e in data["files"]}
            except (OSError, KeyError, json.JSONDecodeError):
                continue
        return out

    def label_path(self, stem: str) -> Path:
        return self.labels / f"{stem}.json"

    def status(self, stem: str, frozen: set[Path]) -> dict:
        p = self.label_path(stem)
        st, todo = "none", True  # todo: Phuoc still has something to do before the hash
        if p.exists():
            try:
                rec = LabelRecord.model_validate_json(p.read_text(encoding="utf-8"))
                st = ("excluded" if rec.exclude else "review" if rec.awaiting_review
                      else "ai_checked" if rec.checked_by == AI_CHECKED
                      else "complete" if rec.complete and rec.source else "partial")
                # a checked bill without a sentence is finished: only the drawn bills need one
                todo = st == "review" or (st == "partial" and (
                    rec.receipt is None or rec.source is None or bool(rec.sentence) != (rec.split is not None)))
            except (ValidationError, OSError):
                st = "broken"
        elif self.drafts and self._draft_path(stem):
            st = "draft"
        return {"status": st, "todo": todo, "locked": p.resolve() in frozen}

    def _draft_path(self, stem: str) -> Path | None:
        p = self.drafts / f"{stem}.json"
        return p if p.exists() else None

    # -- read / write -----------------------------------------------------------------------------
    def load(self, stem: str) -> dict:
        p = self.label_path(stem)
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            try:  # labels saved before sentence_by existed: show what the draw record says
                known = read_sentence_origins(Path(self.manifest_dir) / E2E_DRAW) if self.manifest_dir else {}
                raw["sentence_by"] = sentence_origin(stem, LabelRecord.model_validate(raw), known)
            except ValidationError:
                pass
            return {"source": "label", "record": raw}
        if self.drafts and (d := self._draft_path(stem)):
            raw = json.loads(d.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "label_format" not in raw and "items" in raw:
                raw = {"receipt": raw}  # a bare Receipt draft (e.g. S2 model drafts)
            return {"source": "draft", "record": raw}
        return {"source": "new", "record": None}

    def save(self, stem: str, image: Path, rec: LabelRecord) -> Path:
        self.labels.mkdir(parents=True, exist_ok=True)
        rec.image = image.name
        rec.image_sha256 = hashlib.sha256(image.read_bytes()).hexdigest()
        rec.updated_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        p = self.label_path(stem)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, p)
        return p


def _errors(e: ValidationError) -> list[str]:
    return [f"{'.'.join(str(x) for x in err['loc']) or 'record'}: {err['msg']}" for err in e.errors()]


def check_record(raw: dict, receipt_only: bool) -> tuple[LabelRecord | None, list[str], list[str]]:
    """Validate with pydantic; return (record or None, errors, warnings)."""
    raw = dict(raw)
    raw.setdefault("label_format", LABEL_FORMAT)
    raw.setdefault("image", "?")
    errors: list[str] = []
    warnings: list[str] = []
    if not raw.get("exclude") and raw.get("receipt") is None:
        errors.append("receipt: required unless the photo is excluded")
    try:
        rec = LabelRecord.model_validate(raw)
    except ValidationError as e:
        return None, errors + _errors(e), warnings
    if errors:
        return None, errors, warnings

    r, s = rec.receipt, rec.split
    if r is not None:
        warnings += receipt_warnings(r)
    if s is not None and r is not None:
        n = len(r.items)
        for a in s.assignments:
            if a.item >= n:
                errors.append(f"split: assignment refers to item #{a.item + 1}, receipt has {n} items")
            elif a.units is not None and sum(a.units) > r.items[a.item].quantity + 1e-6:
                errors.append(f"split: item #{a.item + 1}: units add up to {sum(a.units):g}, "
                              f"more than the quantity {r.items[a.item].quantity:g}")
        if s.default_people is not None and not s.default_people:
            errors.append("split: 'shared by default' must include at least one person")
        if len({a.item for a in s.assignments}) != len(s.assignments):
            errors.append("split: an item is assigned twice")
        for t in s.treats:
            for i in t.items or []:
                if i >= n:
                    errors.append(f"split: treat refers to item #{i + 1}, receipt has {n} items")
        sent = (rec.sentence or "").casefold()
        missing = [p for p in s.people if p.casefold() not in sent]
        if sent and missing:
            warnings.append(f"names not found in the sentence: {', '.join(missing)}")
    if not receipt_only and not rec.exclude:
        if not rec.sentence:
            warnings.append("no split sentence yet")
        elif rec.sentence_by is None:
            warnings.append("choose who wrote the sentence ('Người viết câu'): needed before hashing")
        if rec.split is None:
            warnings.append("no split instruction yet")
        if rec.source is None:
            warnings.append("no source yet (own/friend/web): needed before hashing")
    return (None if errors else rec), errors, warnings


def receipt_warnings(r: Receipt) -> list[str]:
    """Arithmetic consistency of printed values. Warnings only: receipts are sometimes wrong."""
    out = []
    items_sum = sum(it.amount for it in r.items)
    for i, it in enumerate(r.items, 1):
        if it.unit_price is not None and round(it.quantity * it.unit_price) != it.amount:
            out.append(f"item #{i}: quantity x unit price = {round(it.quantity * it.unit_price):,} "
                       f"but amount = {it.amount:,}")
    if r.subtotal is not None and r.subtotal != items_sum:
        out.append(f"sum of item amounts = {items_sum:,} but subtotal = {r.subtotal:,}")
    expected = items_sum - r.discount + r.service_fee + (0 if r.vat_included else r.vat)
    if expected != r.total:
        out.append(f"items - discount + fee{'' if r.vat_included else ' + VAT'} = {expected:,} "
                   f"but total = {r.total:,} (difference {r.total - expected:+,})")
    return out


def make_handler(store: Store, cfg: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet: no file names in the console
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _image(self, stem: str) -> Path | None:
            files, _, _ = store.image_files()
            return files.get(stem)

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path in ("/", "/index.html"):
                return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/state":
                files, unsupported, dupes = store.image_files()
                frozen = store.frozen()
                images = [{"stem": s, "name": p.name, **store.status(s, frozen)} for s, p in files.items()]
                return self._json({"config": cfg, "images": images, "unsupported": unsupported,
                                   "duplicates": dupes})
            if url.path == "/api/label":
                stem = q.get("stem", "")
                if self._image(stem) is None:
                    return self._json({"error": "unknown image"}, 404)
                out = store.load(stem)
                out["locked"] = store.label_path(stem).resolve() in store.frozen()
                return self._json(out)
            if url.path == "/image":
                p = self._image(q.get("stem", ""))
                if p is None:
                    return self._send(404, b"not found", "text/plain")
                return self._send(200, p.read_bytes(), MIME[p.suffix.lower()])
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            url = urlparse(self.path)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad json"}, 400)
            stem = body.get("stem", "")
            image = self._image(stem)
            if image is None:
                return self._json({"error": "unknown image"}, 404)
            rec, errors, warnings = check_record(body.get("record") or {}, cfg["receipt_only"])
            if url.path == "/api/check":
                return self._json({"ok": not errors, "errors": errors, "warnings": warnings})
            if url.path == "/api/save":
                if store.label_path(stem).resolve() in store.frozen():
                    return self._json({"ok": False, "errors": ["this label is in a hashed test-set manifest "
                                                               "and is read-only (ADR-0003)"],
                                       "warnings": []}, 409)
                if errors:
                    return self._json({"ok": False, "errors": errors, "warnings": warnings}, 422)
                rec.labeler = cfg["labeler"]  # whoever saves here has reviewed it; replaces "ai-draft"
                store.save(stem, image, rec)
                return self._json({"ok": True, "errors": [], "warnings": warnings,
                                   **store.status(stem, store.frozen())})
            self._send(404, b"not found", "text/plain")

    return Handler


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, default=REAL_DIR / "images")
    ap.add_argument("--labels", type=Path, default=REAL_DIR / "labels")
    ap.add_argument("--drafts", type=Path, help="optional folder of draft labels or bare Receipt JSONs")
    ap.add_argument("--receipt-only", action="store_true", help="hide the split section (e.g. S2 relabeling)")
    ap.add_argument("--labeler", default="Phuoc")
    ap.add_argument("--manifest-dir", type=Path, default=RESULTS_DIR / "test-set")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    args.images.mkdir(parents=True, exist_ok=True)
    args.labels.mkdir(parents=True, exist_ok=True)
    store = Store(args.images, args.labels, args.drafts, args.manifest_dir)
    cfg = {"images": str(args.images), "labels": str(args.labels),
           "drafts": str(args.drafts) if args.drafts else None,
           "receipt_only": args.receipt_only, "labeler": args.labeler}
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store, cfg))
    url = f"http://127.0.0.1:{args.port}/"
    n = len(store.image_files()[0])
    print(f"AiTra labeler on {url}  ({n} images)")
    print(f"  images: {args.images}\n  labels: {args.labels}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
