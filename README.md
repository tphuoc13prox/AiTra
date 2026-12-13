# AiTra

Split Vietnamese restaurant bills from a receipt photo and one sentence. Fine-tuned VLM reads the receipt, a fine-tuned LLM parses who pays for what, and plain code does the math. Runs locally.

> **Status:** in development. The fine-tuned models are not released yet. The app runs today with a demo receipt or an OCR reader, and a rule-based sentence parser.

## How it works

1. **Read** the receipt photo into items, quantities, fees and a total.
2. **Check** that the numbers add up. If they don't, the app points to the line to fix.
3. **Parse** one Vietnamese sentence saying who had, shares or treats what.
4. **Calculate** what each person owes, rounded to 1,000 ₫. This step is plain code, not a model.

## Run it

Needs Python 3.11. Commands are for PowerShell, from the repository root.

```powershell
pip install ".[app]"
python -m aitra.app --host 127.0.0.1
```

Open <http://127.0.0.1:8000>. Without `--host 127.0.0.1` the app also accepts connections from phones on the same Wi-Fi.

To read real photos on the CPU instead of using the demo receipt:

```powershell
pip install ".[app,data,eval]"
$env:AITRA_READER = "ocr"
python -m aitra.app --host 127.0.0.1
```

## Use it

1. Take or choose a photo of the bill, or pick a demo receipt, and press **Đọc hóa đơn** (or **Dùng mẫu**).
2. Compare the lines with the photo and fix any that are wrong.
3. Type who shares what, for example `Phước, Khôi, Nam chia đều, Nam bao`.
4. Press **Chia tiền** to see each person's amount.

The same steps work from the command line:

```powershell
python -m aitra.app.smoke --demo lau "Phước, Khôi, Nam chia đều"
```

## Repository

| Path | What it holds |
|---|---|
| `src/aitra/` | app, calculator, receipt reader, sentence parser, data generation, evaluation |
| `tools/labeler/` | local web tool for labeling receipts ([guide](tools/labeler/README.md)) |
| `experiments/`, `scripts/` | training checks and helper scripts |
| `tests/` | run with `pip install ".[app,data,eval,dev]"`, then `pytest` |

## License

MIT, see [LICENSE](LICENSE).
