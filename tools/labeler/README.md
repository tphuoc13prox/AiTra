# AiTra labeler

Local web tool: receipt photo → `Receipt` JSON, plus the split sentence → `SplitInstruction` JSON,
validated with `aitra.schema`. Standard library only (plus pydantic). Binds to 127.0.0.1.

```powershell
# real receipts (defaults: D:\AiTraData\real\images -> D:\AiTraData\real\labels)
tools\labeler\labeler.bat

# other folders, e.g. S2 correcting relabeled MC-OCR drafts (no split section)
tools\labeler\labeler.bat --images D:\AiTraData\relabeled\images --labels D:\AiTraData\relabeled\labels --drafts D:\AiTraData\relabeled\drafts --receipt-only --labeler Phuoc
```

- One label per image: `<labels>/<stem>.json`, format `aitra-label/1` (`aitra.eval.labels.LabelRecord`).
- `--drafts`: if no label exists yet, the form is pre-filled from `<drafts>/<stem>.json`
  (a label record or a bare `Receipt` JSON).
- A label written by an AI model (`labeler` = `ai-draft`) is listed as "chờ duyệt". Saving it here, changed or not,
  replaces `labeler` with the reviewer's name; `hash_test_set.py` refuses to hash until then.
- A label accepted on two matching AI readings (`ai-checked`) is listed as "AI đọc 2 lần khớp" and can be hashed as is.
  "Lưu & ảnh tiếp" skips it; saving it anyway sets the reviewer's name.
- "Người viết câu" (`sentence_by`: `author` or `ai`) records who wrote the split sentence. Typing into an empty box sets
  `author`; the reviewer changes it when replacing an AI sentence with their own.
- Images: JPG, PNG, WebP. HEIC is listed as unsupported.
- Labels listed in a manifest under `results/test-set/` are read-only (ADR-0003).
- Item numbers in the UI start at 1; JSON indices start at 0.
- Arithmetic checks (qty × unit price, subtotal, total) are warnings, not errors: printed receipts can be wrong, and the label copies what is printed.
- Split matrix: the small number next to a tick is a relative weight. Tick "theo SL" on a row to make the numbers absolute units out of the line's quantity (schema v0.2 `units`); the rest of the line goes to the default group. Units above the quantity and an empty default group are rejected.
