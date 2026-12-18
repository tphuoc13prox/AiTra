# AiTra

Split a Vietnamese restaurant bill from **one photo of the receipt and one sentence**:

> 📷 receipt + "Tôi với An chia đôi lẩu, bia của Bình, An bao trà đá" → who owes how much, rounded to 1,000 ₫.

A fine-tuned vision-language model reads the receipt and a fine-tuned language model reads the sentence. Plain code
then does the math. Everything runs on one laptop with a 6 GB GPU (RTX 4050); the app calls no cloud API, and the
phone talks only to that laptop over the local Wi-Fi.

**Status:** a 15-day project (7–21 Dec 2026). Both models passed their pre-registered tests against their baselines,
but they are far from reliable: **without human correction, about 1 bill in 5 comes out fully right** (see
[Results](#results)). The app is built around that: it shows the items it read and who shares which dish, and asks
you to check both before it shows any amount.

## The app

The page is in Vietnamese and goes one step per screen, with a step strip at the top. **Quay lại** and the browser's
or Android's back button go back one step at a time. The look follows Windows 11 (Fluent 2), with a theme switch:
**Theo máy** (follow the device), **Sáng** (light) or **Tối** (dark).

1. **Ảnh hóa đơn.** **Chụp ảnh** opens the camera; **Chọn ảnh có sẵn** picks a JPEG, PNG or WebP from the phone.
   Reading takes about a minute. The page counts the seconds, and the screen may be turned off meanwhile.
2. **Hóa đơn.** The items read from the photo: name, quantity, unit price, amount, discount, service fee, VAT and
   total. If the items do not add up to the printed total, the app flags the line it suspects and suggests one fix.
   A deleted line can be brought back. The photo can be opened next to the rows to compare line by line: a sheet from
   the side on a phone, a pane beside the steps on a wide screen.
3. **Ai ăn gì?** One sentence on who had what. This step opens **as soon as the photo is sent**, so the sentence can
   be typed while the bill is being read; its button waits for the bill.
4. **Chia món.** Each dish is a card with the people who share it under its name; one tap opens the name toggles, so
   most changes take one or two taps, and **Hoàn tác** undoes the last one. Dishes nobody mentioned are split between
   everyone, and the card says so.
5. **Mỗi người trả.** Each person's amount: dishes split as told, counts such as "Bình 2 lon", treats ("An bao trà
   đá"), discount, service fee and VAT spread in proportion, all rounded to 1,000 ₫ (see below).
   - **VietQR per person:** enter the payer's bank and account number once, and the app draws a VietQR code for each
     person with their amount and a short transfer note. The code is built on the laptop, with no outside service.
   - **Đưa máy cho từng người quét** (hand the phone round): one screen per person who owes the payer, with name,
     amount and QR, so the phone can be passed round the table. People who were treated or owe 0 ₫ are skipped.
6. **Sổ** (ledger, several bills): keep a running ledger for a trip or an evening, record who paid the restaurant
   and transfers between people, and get a short settle-up list, **Ai chuyển cho ai** (who transfers to whom), with at
   most one transfer fewer than the number of people. The settle-up list has QR buttons too.

When a bill or a sentence was read the backup way (see below), the step says so in an amber line and asks you to
check each row.

**Rounding.** Everyone is rounded down to 1,000 ₫, then the people with the largest remainders get 1,000 ₫ more until
the sum equals the bill's total rounded to 1,000 ₫ (largest remainder). So the amounts always add up, and nobody pays
more than 999 ₫ above or below their exact share.

## How it works

1. **Reader.** `Qwen/Qwen2-VL-2B-Instruct` with a QLoRA adapter reads the photo into JSON line items.
   - If the output fails strict validation, the app first **repairs small slips** and validates again: numbers with
     leading zeros (weighed quantities such as `0400`), quantity and unit price swapped, an item code before a name,
     option lines with no amount, and letters of other scripts in a name. No amount is invented.
   - If that also fails, an **OCR + regex reader** (EasyOCR) answers instead, and the page shows the fallback notice.
2. **Consistency check** (plain code) compares the items with the printed total.
3. **Parser.** `Qwen/Qwen3-1.7B` with a QLoRA adapter (FT-2) turns the sentence into a split instruction: who shares
   which dish, counts and treats. If its output is not valid or does not fit the receipt, **keyword rules** answer
   instead, again with a notice.
4. **Calculator and ledger** (plain code, no model).

Each answer records which engine produced it. Both models stay loaded together within a 4.5 GiB GPU budget.

## Run it

Tested only on the author's laptop: Windows 11, Python 3.11, RTX 4050 Laptop 6 GB, PyTorch 2.11 with CUDA 12.8 wheels.

### Without models (stub mode)

Every photo reads as a sample receipt, and sentences are read by the keyword rules. Good for trying the flow on any
machine.

```powershell
conda create -n aitra python=3.11 -y
```

```powershell
conda activate aitra; pip install -e ".[app,data]"
```

```powershell
$env:PYTHONPATH = "src"; python -m aitra.app --host 0.0.0.0 --port 8000
```

### With the models

1. Install PyTorch with CUDA, then the remaining extras:

   ```powershell
   pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
   ```

   ```powershell
   pip install -e ".[app,data,train,eval]"
   ```

2. Download the two base models at the pinned revisions (about 4.2 GB and 3.8 GB on disk):

   ```powershell
   huggingface-cli download Qwen/Qwen2-VL-2B-Instruct --revision 1860c46f12b7449d0f5b426a7474ab715342bc65
   ```

   ```powershell
   huggingface-cli download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
   ```

   The app looks for them in `HF_HOME`, then `<AITRA_DATA>/hf`, then the default Hugging Face cache, and never
   downloads anything itself.

3. Download the two adapters from the Hugging Face Hub.

   The adapter repositories go online with the v1.0 release.

   | Adapter | Hub repository | SHA-256 of `adapter_model.safetensors` |
   |---|---|---|
   | Receipt reader (Qwen2-VL-2B) | `tphuoc13prox/aitra-reader-qwen2vl-2b-qlora` | `10d7ab72c455799f1a922127d4a950347b4164ba52497e68db6b142ab146d021` |
   | Sentence parser (Qwen3-1.7B, FT-2) | `tphuoc13prox/aitra-parser-qwen3-1.7b-qlora` | `9595bc1a4ae7e389010a26ede75a7e7b873b06c370a8c1f4fcea5dbf152a35b7` |

   ```powershell
   huggingface-cli download tphuoc13prox/aitra-reader-qwen2vl-2b-qlora --local-dir D:/AiTraData/checkpoints/reader/reader-ft/step-01198
   ```

   ```powershell
   huggingface-cli download tphuoc13prox/aitra-parser-qwen3-1.7b-qlora --local-dir D:/AiTraData/checkpoints/parser/ft2/step-00740
   ```

   Those are the folders the app reads by default: `<AITRA_DATA>/checkpoints/reader/reader-ft/step-01198` and
   `<AITRA_DATA>/checkpoints/parser/ft2/step-00740`, where `AITRA_DATA` defaults to `D:/AiTraData`. To keep the
   adapters anywhere else, download them there and point the app at each folder:

   ```powershell
   $env:AITRA_READER_ADAPTER = "C:/models/aitra-reader"; $env:AITRA_PARSER_ADAPTER = "C:/models/aitra-parser"
   ```

   Each folder must hold `adapter_config.json` and `adapter_model.safetensors`; the app stops with a message if one is
   missing rather than answer with the base model.

4. Start the app with the model chains:

   ```powershell
   $env:PYTHONPATH = "src"; $env:AITRA_READER = "vlm,ocr"; $env:AITRA_PARSER = "llm"; python -m aitra.app --host 0.0.0.0 --port 8000
   ```

   The page opens at once and says the models are loading (about 40 s). Leave `ocr` out of `AITRA_READER` if the OCR
   extras are not installed.

Tests: `pip install -e ".[dev]"`, then `python -m pytest`.

### On a phone

The app prints two addresses: `http://127.0.0.1:8000` on the laptop, and a `http://192.168.x.x:8000` address for a
phone on the **same Wi-Fi** (type the `http://`). If Windows asks whether Python may use the network, allow it on
private networks.

- **Android, Chrome and Edge:** before loading the page, the browser may ask for permission to access devices on the
  **local network**. Allow it. If it was refused or never asked, the page does not open: look for the local network
  permission in the site permissions (the icon left of the address bar), in the browser's site settings, or in
  Android's app permissions for the browser. Where it sits differs between phones.
- **The app has no password** and listens on the local network, so anyone on the same Wi-Fi can open it while it
  runs. Run it only on a network you trust (or pass `--host 127.0.0.1` to keep it on the laptop), and stop it with
  Ctrl+C when done; that also frees the GPU.

## Hands-on test (16–18 Dec 2026)

The author tried the app on a phone over Wi-Fi (16–17 Dec) and in the laptop's browser with receipt photos from
public web pages, not in the test set (18 Dec). These are observations the author reported, not measurements; no bill content is given
here.

- One bill was read in 59 s, 13 lines.
- A VietQR code from the app scanned in a banking app with the right recipient name and amount.
- After manual correction, the splits came out right. For example, a two-person bill came out exactly right after
  one correction: removing a whole-person treat the parser had added.
- The problems found are listed under [Limitations](#limitations): treats, sensitivity to small edits, cropped
  photos and supermarket receipts. Some reader slips seen in these tests are now repaired in the app (see
  [How it works](#how-it-works)); that repair was not part of any scored run.

## Privacy

- **Photos** are written to a temporary file on the laptop for the reader and deleted right after reading, or when
  the app stops. They are never sent anywhere else.
- **The bill, the ledger, the payer's bank account and the theme choice** are kept only in the browser
  (`localStorage`) on the device you use. The laptop keeps a reading's result in memory for at most an hour so that
  the page can collect it, and forgets everything on restart. VietQR codes are drawn on the laptop from what the page
  sends; nothing is looked up online.
- **No accounts, no analytics, no cloud API.**

## Results

**How the numbers were made.** Every test set was hashed before any evaluated system ran on it, scored once per
gate, and every access by code was logged. Each test was pre-registered: metric, baseline and pass rule were written
down before the data existed, and changes were made only by dated amendments recorded before the affected run.
Intervals are 95% bootstrap confidence intervals (B = 10,000, seed 20261213). **A gate passes only if the lower bound
of the paired gain over the baseline is above 0.** Failed tests are reported, not hidden.

**Test sets** (none published; no test image, sentence or label is in this repository):

| Set | Size | What |
|---|---|---|
| Real receipts, batch A (hashed 13 Dec) | 51 bills, 381 items | food-and-drink bills from public web pages, posted by other people; none photographed by the author |
| Split sentences, batch S (hashed 14 Dec) | 120 sentences | all drafted by an AI model with their labels; each reviewed by the author |
| End-to-end bills | 32 bills of batch A | 30 sentences drafted by an AI model, 2 written by the author |

**How the receipts were labeled.** The receipt labels were drafted by an AI model in a session kept separate from
model development. A different AI model then read every photo again without seeing the drafts, and a script compared
the two readings. **33 labels were checked by the author against the photo; 18 were accepted on two matching AI
readings without human review.** The author checked every bill where the readings differed or something was unclear
(7 flagged bills) and 15 drawn at random from the rest. 4 of the 33 reviewed drafts were corrected, none of them
among those 15. The author found no error in a first pass; the 4 corrections came after the second AI reading pointed
to specific bills. The photos were processed by an external AI service for these steps. Neither AI model is one of the
systems evaluated here, and the photos, drafts and labels were not used for training, prompts or rules.

**Where the split sentences come from.** Almost no test sentence was written by a real user. For Gate 3, an AI model
drafted 120 sentences with their labels, in a separate session with no access to the training data, the templates,
the rules baseline or any model result. The author then reviewed every row and approved all 120 unchanged. A second
AI session solved them with the labels hidden and agreed on all 120; that is another AI reading, not a second human
check. So Gate 3 measures wording that is independent of the training data, not real user language. For the
end-to-end test, an AI model drafted sentences and split tables for 30 randomly drawn bills, reading only the receipt
text, with no access to training data, model outputs or results. A different AI model re-derived the split tables from
the sentences alone; the author reviewed part of the bills (22 of the 32 end-to-end labels), not every one.

### Gate 1 — does a VLM fine-tune fit the laptop? Failed as pre-registered, passed by a human decision

Four criteria on a 50-step QLoRA run: no out-of-memory, peak reserved memory ≤ 4.50 GiB, median step ≤ 5.0 s, and the
loss over steps 46–50 at most half of steps 1–5. **No run met all four. The loss criterion failed in every run** (ratio
0.60–0.68 against ≤ 0.50). Qwen2-VL-2B met the first three at its second retry (3.85 GiB, 3.41 s per step).

| Candidate | No OOM | Peak reserved | Median step | Loss ratio |
|---|---|---|---|---|
| Vintern-1B-v3_5, primary | pass | 3.28 GiB, pass | 3.06 s, pass | 0.638, **fail** |
| Qwen2-VL-2B, primary | pass | 4.504 GiB, fail | 8.04 s, fail | 0.656, fail |
| Qwen2-VL-2B, retry 1 | pass | 4.506 GiB, fail | 4.97 s, pass | 0.683, fail |
| Qwen2-VL-2B, retry 2 | pass | 3.85 GiB, pass | 3.41 s, pass | 0.605, **fail** |

A CPU diagnosis ruled out a bug: the loss fell steadily and was still falling at step 50; the dummy target was about
43% random digits, which are slow to learn. The author, with the AI session coordinating the project, judged the loss
threshold miscalibrated for its purpose (telling "it learns" from "it is broken") and went ahead with Qwen2-VL-2B. **The threshold was not
changed and nothing was re-run.** Qwen2-VL-2B (Apache-2.0) was chosen over Vintern-1B (CC-BY-NC-4.0) for its license,
under a rule set before any result. Gate 2 was the real test of whether fine-tuning helps.

### Gate 2 — receipt reader on real receipts: passed

51 web receipts, 381 items, scored once on 14 Dec.

| System | Line-item F1 (strict) | Item F1, quantity and amount only | Total match | Parse failures |
|---|---|---|---|---|
| Fine-tuned (QLoRA) | **0.408** [0.317, 0.502] | 0.672 [0.561, 0.777] | 0.941 [0.863, 1.000] | 2 (3.9%) |
| Zero-shot (same base model) | 0.118 [0.061, 0.183] | 0.382 [0.269, 0.503] | 0.255 [0.137, 0.373] | 12 (23.5%) |
| OCR + regex | 0.067 [0.031, 0.117] | 0.519 [0.423, 0.610] | 0.392 [0.255, 0.529] | 2 (3.9%) |
| **Gain fine-tuned − zero-shot** | **+0.290 [+0.184, +0.394]** → passed | | | |

A strict match needs the right item name, quantity and amount. The gain over OCR + regex is +0.341 [+0.252, +0.433].

- **The gate passed, but the reader is far from reliable on item lines.** It gets the total right on 48 of 51 bills,
  but strict item F1 is only 0.408, and 0.672 even when names are ignored. The split depends on the item lines, so a
  right total does not mean a right split.
- **Real receipts are much harder than synthetic ones.** The same model scored 0.897 [0.880, 0.913] and 0.844
  [0.825, 0.863] on the two synthetic dev sets.

### Gate 3 — split parser on sentences independent of the training data: passed, low absolute score

120 sentences, all drafted by an AI model and reviewed by the author; scored once on 15 Dec.

| System | Exact match | Per-item accuracy | Treats right | Output not parsed |
|---|---|---|---|---|
| Fine-tuned (QLoRA, FT-2) | **0.317** [0.233, 0.400] | 0.601 | 0.600 | 3.3% |
| Keyword rules v2 (pre-registered baseline) | 0.117 [0.058, 0.175] | 0.271 | 0.725 | 2.5% |
| Keyword rules v3 (informational) | 0.125 [0.067, 0.192] | 0.301 | 0.733 | 2.5% |
| Zero-shot, same base model (informational) | 0.000 [0.000, 0.000] | 0.014 | 0.000 | 95.0% |
| **Gain fine-tuned − rules v2** | **+0.200 [+0.108, +0.292]** → passed | +0.330 | −0.125 [−0.225, −0.025] | |
| Gain fine-tuned − rules v3 | +0.192 [+0.100, +0.283] | +0.299 | −0.133 | |

Exact match means every item's per-person shares and every treat match the label.

- **The gate passed, but only about 1 sentence in 3 is fully right** (38 of 120). On synthetic dev the same model
  scored 0.770, so it does much worse on wording it was not trained on, even though these sentences are AI-drafted
  and probably cleaner than what people type.
- **It handles treats ("X bao …") worse than the keyword rules:** 0.600 against 0.725, a difference whose interval is
  below zero. It beats the rules on items and people.
- **Zero-shot scored 0:** for 95% of the sentences its output could not be parsed at all.
- **Rules v2 vs v3.** v2 splits a multi-word name ("Minh Anh") into several people; v3 is v2 plus that one fix, frozen
  after Gate 3's rule was set, so v2 still decides the gate. Here the fix helped little (1 of 17 sentences with a
  multi-word name).
- **Descriptive breakdowns** (they decide nothing): with the speaker ("tui", "mình", "tôi") in the label, n = 41,
  fine-tuned 0.317 [0.171, 0.463]; without, n = 79, 0.316 [0.215, 0.418]. With a multi-word name, n = 17, fine-tuned
  0.294 [0.118, 0.529] against 0.000 for rules v2; without, n = 103, 0.320 [0.233, 0.408] against 0.136.
- **A fixed output step** writes a person the model names exactly "tui", "mình" or "tôi" as `Tôi`, because the labels
  use that convention and the prompt does not state it. It was added on 14 Dec, after a probe on 8 self-written
  sentences, before any Gate 3 prediction, and applies to the zero-shot model too.

### End to end — photo + sentence → amounts, no human correction

32 bills of batch A that have a sentence (19 without one are left out); 30 sentences AI-drafted, 2 written by the
author. Run once on 15 Dec through the app's own pipeline, with the fallbacks on.

| Metric | Result |
|---|---|
| **Bills where every person is within 1,000 ₫** | **0.188** [0.062, 0.344] (6 of 32) |
| Persons within 1,000 ₫ | 0.246 [0.107, 0.398] (32 of 130) |
| Error per person, median / mean | 71,000 ₫ / 3,909,143 ₫ |
| Pipeline failures (no amounts at all) | 0 of 32 |
| Latency per bill, median [95% CI] / p90 / mean | 72 s [65, 91] / 120 s / 79 s |
| Model loading, once | 38.6 s |

- **Without human correction the pipeline gets about 1 bill in 5 fully right**, and a quarter of the people within
  1,000 ₫. Every bill produced amounts, so a wrong split looks like a right one. **The correction step in the app is
  required, not optional:** check the item lines and who shares what before trusting any amount.
- A bill is right only if both the reader and the parser are right, so this is lower than either gate.
- **The mean error is dominated by two bills** whose errors add up to about 447 and 64 million ₫ (93% of all error);
  their cause was not examined. In 6 of 32 bills the predicted set of people differs from the label.
- **Fallbacks** (counted after scoring): the fine-tuned reader answered all 32 bills; the fine-tuned parser answered
  28 and the keyword rules 4, where its output was not valid or did not fit the receipt that was read.
- Neither author-written sentence was among the 6 right bills. Latency excludes one warm-up bill on a synthetic photo.
- This run predates the app's reader repair and fallback notices (added 17–18 Dec); no scored run includes them.

## What did not work

- **Gate 1 failed as pre-registered** (loss criterion) and was passed by a human decision; see above.
- **The parser's first training data failed its human audit: 13 of 50 pairs right, where at least 45 were needed.**
  The author marked 50 random machine-paraphrased training pairs on 14 Dec, after the first fine-tuned parser (FT-1)
  had been trained on them.
  - 29 of the 37 wrong pairs are right under one convention the audit screen did not show: a dish nobody mentions is
    shared by everyone. The author kept that as a product rule after the audit (the scoring rule already said so, and
    no test label changed). Counting these 29 as right gives 42 of 50, still a fail.
  - 8 are wrong even with that convention: 5 put the whole bill on one person, 2 list the excluded person among the
    sharers, and in 1 a moved comma hides whose dish it is. This second reading was done by an AI model, not by the
    author.
  - Most of these errors come from the templates (about 95% of the training pairs), which the audit did not sample;
    the synthetic dev sets have the same errors.
  - **What was done:** a stricter filter in code removed 1,481 of 5,012 training pairs. A second audit of 50 pairs on
    the cleaned data, with the convention on the screen, found 49 right (marked by the author, by their own
    statement). A second parser (FT-2) was trained from the base model on 5,912 pairs: the cleaned ones plus pairs made
    by code for two kinds of sentence FT-1 handled badly.
- **FT-2 is better at some sentences and worse at others.** A rule closed before its training chose it over FT-1.
  Exact match on synthetic sentences:

  | Set | n | FT-2 | FT-1 |
  |---|---|---|---|
  | Original dev | 500 | **0.770** [0.732, 0.806] | 0.978 [0.964, 0.990] |
  | Original second dev set (4 sentence patterns never trained on) | 789 | **0.788** [0.759, 0.816] | 0.911 [0.891, 0.930] |
  | Shared dish named ("X món A, Y món B, món C chia đều") | 113 | 0.965 [0.929, 0.991] | 0.177 [0.106, 0.248] |
  | The person typing is "tui", "mình" or "tôi" | 653 | 0.965 [0.949, 0.979] | 0.721 [0.686, 0.755] |

  - The drop on the original sets is partly a real loss of skill, not only bad labels: an AI model read 60 of the 251
    filtered-out sentences that FT-2 misses, and in 26 the sentence is clear, the stored answer right and FT-2 wrong.
  - **FT-2 is weak on "the rest goes to these people" and on some exclusions ("khỏi").** The filter was too broad and
    removed most training sentences of these kinds; the selection rule looked only at filtered dev sets, so it did not
    catch this. On synthetic dev sentences where the rest goes to named people, FT-2 scores 0.64 (n = 195), against 0.89
    for FT-1.
  - The two gains are probably overstated for free wording, because code built those test sentences the same way as
    the added training pairs.
- **A third parser (FT-3) was not chosen.** It was trained with the filter corrected, under a rule closed before its
  training. On the sentences FT-2 had lost it gained only +1.9 points [−2.6, +6.4] over FT-2, where +8.0 with an
  interval above 0 was required. FT-2 stayed. The choice was made before any Gate 3 prediction.
- **Zero-shot Qwen3-1.7B scored 0 at Gate 3**; even with format errors forgiven it was exact on 8.5% of 200 synthetic
  dev sentences.
- **End to end, 6 of 32 bills were fully right without correction**, although both gates passed.

## Limitations

- **Always check "Hóa đơn" and "Chia món" before you pay.** Without correction about 4 bills in 5 are wrong somewhere,
  and the parser gets only about 1 sentence in 3 fully right (Gate 3 exact match 0.317). Every bill still produces
  amounts, so a wrong split looks like a right one.
- **Treats.** The parser can confuse "X pays for one of Y's dishes" with "X treats Y entirely". In the hands-on test, a
  sentence where one person paid for another's single drink came out as a whole-person treat, so that person owed
  0 ₫; it had to be fixed on **Chia món**. At Gate 3 the fine-tuned parser got treats right less often than the
  keyword rules (0.600 against 0.725).
- **"The rest goes to these people" and some exclusions ("khỏi")** are weak spots of the parser (see
  [What did not work](#what-did-not-work)).
- **Small edits can change the answer.** In the hands-on test, correcting one letter in an item name changed how the
  same sentence was split. The same input always gives the same answer (greedy decoding), but a slightly different
  input may not.
- **Dishes nobody mentions are split between everyone.** This is a fixed rule, not a guess about what you meant.
- **Item lines are often wrong.** On real receipts the reader got 94% of the totals right but only 0.408 strict
  item F1.
- **Take a straight photo of the whole bill.** In testing, a still taken from a video and a cropped photo gave
  item names shifted against their amounts.
- **Food and drink bills only; supermarket and retail receipts are out of scope.** In the hands-on test the reader's
  output on a supermarket receipt failed validation twice, and the app fell back to the OCR reader, whose item names
  were poor. Such receipts have item codes before the names, a two-line layout, weighed fractional quantities and
  abbreviated names without accents. The app now repairs some of these slips; that was not tested on a new
  supermarket receipt.
- **Hardware and speed.** Needs a CUDA GPU with about 6 GB; about a minute or more per bill (72 s median end to end).
  Install and run were tested on the author's Windows laptop only.
- **Small test sets.** 51 receipts, 120 sentences and 32 end-to-end bills give wide intervals.
- **Not every label was checked by a person.** 18 of 51 receipt labels were accepted because two AI readings matched;
  two readings can share a mistake. Receipt labels started from AI drafts, which makes their errors easier to miss.
  Errors that were missed are in the labels, and their effect on the results is not known.
- **All test receipts come from the web.** They were photographed and chosen for posting by other people, and an AI
  model searched for them and chose which met the written criteria, so they may be cleaner and easier than receipts
  in real use. Apart from the hands-on test above, how the reader does on a user's own photos was not measured.
- **Synthetic training data.** The reader trained on rendered receipts only, no real photos; the parser trained on
  generated sentences. Wording the generators never produced will be read less reliably.
- **Almost no test sentence comes from a real user.** The AI-drafted sentences may be more regular and explicit than
  what people type, so both the parser and the end-to-end results may be better than in real use.
- **Rounding:** with largest remainder, a person can pay up to 999 ₫ more or less than their exact share; the amounts
  always add up to the total rounded to 1,000 ₫. In the ledger, debts use each bill's rounded amounts.

## Future work

- **Payments written as a sentence** ("Hùng trả 500 tiền mặt, còn lại Lan quẹt thẻ"). The ledger takes them as rows
  for now.
- Real user sentences and the author's own receipt photos as a test set.
- Supermarket and retail receipts.

## Models, data and licenses

**This project:** code under the MIT license (`LICENSE`, © 2026 Phuoc Phan). The adapters are fine-tuned on the base
models below and are subject to their licenses. Adapters on the Hugging Face Hub: Apache-2.0.

**Models.** License checked in the `LICENSE` file and model card of each model at the pinned revision.

| Model | Role | Revision | License |
|---|---|---|---|
| [`Qwen/Qwen2-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) | receipt reader base, fine-tuned with QLoRA | `1860c46f12b7449d0f5b426a7474ab715342bc65` | Apache-2.0 |
| [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) | sentence parser base, fine-tuned with QLoRA | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Apache-2.0 |
| [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | wrote seed lines, joiners, names and paraphrases for the parser's training sentences (data generation only, not shipped) | `cdbee75f17c01a7cc42f958dc650907174af0554` | Apache-2.0 |
| [EasyOCR](https://github.com/JaidedAI/EasyOCR) 1.7.2 | OCR + regex fallback reader and Gate 2 baseline | 1.7.2 | Apache-2.0 (package); the license of its downloaded detector and recognizer weights was not separately confirmed |

Qwen models © Alibaba Cloud / Qwen team. AiTra does not redistribute the base models; download them from the links above.

**VietQR.** The transfer codes follow the VietQR format of NAPAS (EMVCo merchant-presented QR, NAPAS 247 transfer
to an account). AiTra builds the payload and draws the QR code with its own code (`src/aitra/vietqr.py`,
`src/aitra/qr.py`, following ISO/IEC 18004 and Project Nayuki's description of a QR encoder), with no QR library or
outside service. The list of bank codes (BIN) shown in the app was read from the public `api.vietqr.io` bank list
on 16 Dec 2026. VietQR is a NAPAS service; AiTra is not affiliated with NAPAS or any bank.

**Data.**

| Source | Used for | License |
|---|---|---|
| [`vovanphuc/smartmenu`](https://github.com/vovanphuc/smartmenu) @ `169e682b` | dish names and prices rendered into synthetic training receipts | MIT (repository `LICENSE`, © 2022 Vo Van Phuc). The names come from the Quy Nhon AI Hackathon 2022 "Smart Menu" menus, which have no public license; the files are not redistributed here. |
| Printed receipt wording (`src/aitra/data/receipts/field_labels.json`) | text in synthetic receipt images | part of this repository (MIT) |
| Seed lines, joiners, names and paraphrased training sentences | parser training | machine-generated by Qwen3-4B-Instruct-2507 (Apache-2.0); answers computed by code; not published |
| Instruction prompts (one sentence each for the reader and the parser) | model input | written by the author; in `src/aitra/reader/prompt.py` and `src/aitra/parser/instruction_vi.txt` |
| Receipt photos from public web pages | test set only | third-party photos, copyright of their authors; stored locally, never published, never used for training or prompts |
| Test labels, test sentences, end-to-end sentences and split tables | evaluation only | drafted by an AI model as described under [Results](#results); not published |

**Not used:** MC-OCR 2021, a set of real Vietnamese receipt photos: its terms are not public (it was given out under
a signed agreement, and the challenge site no longer resolves), and the photos may hold personal data, so it was not
downloaded or used at all. `5CD-AI/Viet-Menu-gemini-VQA` and `5CD-AI/Viet-Receipt-VQA` are no longer public, and
their labels were generated by a closed model. **No text written by a closed API model is in any training data.** An AI
coding assistant wrote the code and the data-generation prompts, and accepted or rejected seed lines that
Qwen3-4B had written; it wrote no training text.

**Software** (versions pinned in `pyproject.toml`; licenses as declared by each installed package): PyTorch
(BSD-3-Clause), Transformers, PEFT, Accelerate, qwen-vl-utils, safetensors and huggingface-hub (Apache-2.0),
bitsandbytes (MIT), pydantic (MIT), NumPy (BSD-3-Clause and others), Pillow (MIT-CMU), FastAPI (MIT), Uvicorn
(BSD-3-Clause), python-multipart (Apache-2.0), EasyOCR (Apache-2.0) with OpenCV headless (Apache-2.0), scikit-image,
SciPy and Shapely (BSD).

**Thanks** to the Qwen team for the base models, to JaidedAI for EasyOCR, to NAPAS for VietQR, and to the author of `vovanphuc/smartmenu` and the Quy Nhon AI
Hackathon 2022 Smart Menu participants for the menu data.

## How this was built

A 15-day project (7–21 Dec 2026) on one laptop. The author ran it with several AI coding sessions working in parallel,
one per part (reader, training data, parser, app, evaluation), under pre-registered experiment plans that were frozen
before each run and changed only by dated amendments. Held-out test sets were hashed before any evaluated
system saw them and scored once per gate. The plans, decision records and result files are kept with the author.
