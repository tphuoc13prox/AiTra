# AiTra

Split a Vietnamese restaurant bill from **one photo of the receipt and one sentence**:

> 📷 receipt + "Tôi với An chia đôi lẩu, bia của Bình, An bao trà đá" → who owes how much, rounded to 1,000 ₫.

A fine-tuned vision-language model reads the receipt, a fine-tuned language model reads the sentence, and plain code
does the math. Everything runs on one laptop with a 6 GB GPU; the app calls no cloud API.

**How good is it?** Both models beat their baselines, but **without human correction only about 1 bill in 5 comes out
fully right**. So the app shows what it read and who shares which dish, and asks you to check both before it shows
any amount.

## The app

One step per screen, in Vietnamese, on the laptop or on a phone over the same Wi-Fi:

1. **Ảnh hóa đơn:** take or choose a photo. Reading takes about a minute.
2. **Hóa đơn:** check the items against the photo. The app warns when they do not add up to the printed total.
3. **Ai ăn gì?:** write one sentence, even while the bill is still being read.
4. **Chia món:** fix who shares each dish in one or two taps.
5. **Mỗi người trả:** each person's amount, with a VietQR code to pay back whoever paid.

A ledger (**Sổ**) adds up several bills and lists who transfers to whom.

## How it works

| Step | Model | If the output is not valid |
|---|---|---|
| Read the receipt | Qwen2-VL-2B + QLoRA adapter | repair small slips, then fall back to OCR + regex |
| Read the sentence | Qwen3-1.7B + QLoRA adapter | fall back to keyword rules |
| Check the total, split, round | plain code, no model | – |

The page says so when a fallback answered. Discount, service fee and VAT are spread in proportion, and the rounded
amounts always add up to the bill's total rounded to 1,000 ₫.

## Results

Test sets were hashed before any evaluated system ran on them, and the pass rules were written down in advance.
Brackets are 95% bootstrap confidence intervals.

| Test | AiTra | Baseline | Gain |
|---|---|---|---|
| Receipt items, strict F1 (51 real bills) | **0.408** | 0.118 zero-shot | +0.290 [+0.184, +0.394] |
| Sentence fully right (120 sentences) | **0.317** | 0.117 keyword rules | +0.200 [+0.108, +0.292] |
| Photo + sentence, every person within 1,000 ₫ (32 bills) | **0.188** [0.062, 0.344] | – | – |

The median time per bill is 72 s. The test labels and almost all test sentences were drafted by an AI model; the author
reviewed all 120 sentences and 33 of the 51 receipt labels. How the tests were made, and what failed, is in the
[v1.0 README](https://github.com/tphuoc13prox/AiTra/blob/v1.0/README.md#results).

## Run it

Tested on Windows 11, Python 3.11 and an RTX 4050 Laptop GPU (6 GB).

**Try the flow without models** (every photo reads as a sample receipt):

```powershell
conda create -n aitra python=3.11 -y
```

```powershell
conda activate aitra; pip install -e ".[app,data]"
```

```powershell
$env:PYTHONPATH = "src"; python -m aitra.app --host 0.0.0.0 --port 8000
```

**With the models:**

1. Install PyTorch with CUDA and the other packages:

   ```powershell
   pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
   ```

   ```powershell
   pip install -e ".[app,data,train,eval]"
   ```

2. Download the two base models (about 8 GB):

   ```powershell
   huggingface-cli download Qwen/Qwen2-VL-2B-Instruct --revision 1860c46f12b7449d0f5b426a7474ab715342bc65
   ```

   ```powershell
   huggingface-cli download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
   ```

3. Download the two AiTra adapters ([reader](https://huggingface.co/tphuoc13prox/aitra-reader-qwen2vl-2b-qlora),
   [parser](https://huggingface.co/tphuoc13prox/aitra-parser-qwen3-1.7b-qlora)):

   ```powershell
   huggingface-cli download tphuoc13prox/aitra-reader-qwen2vl-2b-qlora --local-dir models/aitra-reader
   ```

   ```powershell
   huggingface-cli download tphuoc13prox/aitra-parser-qwen3-1.7b-qlora --local-dir models/aitra-parser
   ```

4. Start the app:

   ```powershell
   $env:AITRA_READER_ADAPTER = "models/aitra-reader"; $env:AITRA_PARSER_ADAPTER = "models/aitra-parser"
   ```

   ```powershell
   $env:PYTHONPATH = "src"; $env:AITRA_READER = "vlm,ocr"; $env:AITRA_PARSER = "llm"; python -m aitra.app --host 0.0.0.0 --port 8000
   ```

**On a phone:** open the `http://192.168.x.x:8000` address the app prints, on the same Wi-Fi. If the page does not
open, allow the browser's **local network** permission on the phone, and allow Python on private networks in Windows.
The app has no password, so run it only on a network you trust.

**Tests:** `pip install -e ".[dev]"`, then `python -m pytest`.

## Privacy

Photos stay on the laptop and are deleted right after reading. The bill, the ledger and the bank account are kept in
your browser; the laptop holds a reading in memory for at most an hour. VietQR codes are drawn on the laptop.

## Limitations

- **Always check "Hóa đơn" and "Chia món" before you pay.** A wrong split looks just like a right one.
- The parser can confuse paying for one of someone's dishes with treating that person entirely, and a small edit to
  an item name can change the split.
- Take a straight photo of the whole bill. Supermarket and retail receipts are out of scope.
- The test sets are small, and the models were trained on synthetic data only.

The full list is in the [v1.0 README](https://github.com/tphuoc13prox/AiTra/blob/v1.0/README.md#limitations).

## Credits and license

The code is MIT ([LICENSE](LICENSE)) and the adapters are Apache-2.0. Built on Qwen2-VL-2B and Qwen3-1.7B (Qwen team,
Apache-2.0), EasyOCR (JaidedAI, Apache-2.0), the VietQR format (NAPAS) and menu data from
[`vovanphuc/smartmenu`](https://github.com/vovanphuc/smartmenu) (MIT). AiTra is not affiliated with NAPAS or any bank.
Every model, data source and license is listed in the [v1.0 README](https://github.com/tphuoc13prox/AiTra/blob/v1.0/README.md#models-data-and-licenses).

A 15-day project (December 2026). The author ran it with several AI coding sessions working in parallel; an AI coding
assistant wrote the code.
