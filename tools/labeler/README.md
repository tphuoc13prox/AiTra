# AiTra labeler

Local web tool: receipt photo → `Receipt` JSON, plus the split sentence → `SplitInstruction` JSON,
validated with `aitra.schema`. Standard library only (plus pydantic). Binds to 127.0.0.1.

```powershell
$env:PYTHONPATH = "src"
python tools\labeler\server.py --images C:\path\to\images --labels C:\path\to\labels
```

- One label per image: `<labels>/<stem>.json`.
- `--drafts <folder>`: if no label exists yet, the form is pre-filled from `<drafts>/<stem>.json`.
- `--receipt-only`: hide the split section.
- Images: JPG, PNG, WebP. HEIC is listed as unsupported.
- Arithmetic checks are warnings, not errors: printed receipts can be wrong, and the label copies what is printed.
- Split matrix: the small number next to a tick is a relative weight. Tick "theo SL" on a row to make the numbers absolute units out of the line's quantity; the rest of the line goes to the default group.
