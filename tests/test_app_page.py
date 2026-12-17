"""Checks of the page script that need no browser: CPU only, Node is not installed here."""

import re
from pathlib import Path

APP_JS = Path(__file__).resolve().parents[1] / "src" / "aitra" / "app" / "static" / "app.js"
DOM_INSERT = re.compile(r"\.(replaceChildren|append|prepend|after|before)\(")


def _call_args(src: str, start: int) -> list[str]:
    """Top-level arguments of the call whose "(" is at ``start``; strings and template literals skipped."""
    args, depth, i, cur = [], 0, start, []
    while i < len(src):
        c = src[i]
        if c in "\"'`":
            j = i + 1
            while src[j] != c:
                j += 2 if src[j] == "\\" else 1
            cur.append(src[i:j + 1])
            i = j + 1
            continue
        if c in "([{":
            depth += 1
            if depth == 1:
                i += 1
                continue
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                args.append("".join(cur).strip())
                return [a for a in args if a]
        elif c == "," and depth == 1:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    raise AssertionError("unbalanced call")


def test_no_null_reaches_the_dom():
    """DOM methods write ``null`` as the text "null" (seen on the phone, 16 Dec, under "Giảm giá").
    ``h()`` skips null children; arguments given straight to these methods must not be null."""
    src = APP_JS.read_text(encoding="utf-8")
    bad = []
    for m in DOM_INSERT.finditer(src):
        for arg in _call_args(src, m.end() - 1):
            if arg.startswith("..."):
                continue  # a spread list: checked by the .filter(Boolean) convention below
            if arg == "null" or re.search(r"[?:]\s*null\s*$", arg) or re.match(r"^[^?]*\?\s*null\s*:", arg):
                bad.append(f"line {src.count(chr(10), 0, m.start()) + 1}: {arg[:70]}")
    assert not bad, "null can reach the page:\n" + "\n".join(bad)


def test_spread_lists_with_null_are_filtered():
    src = APP_JS.read_text(encoding="utf-8")
    bad = []
    for m in DOM_INSERT.finditer(src):
        for arg in _call_args(src, m.end() - 1):
            if arg.startswith("...[") and re.search(r"[?:]\s*null\b", arg) and not re.search(r"\]\s*(\.flat\(\))?\.filter\(Boolean\)$", arg):
                bad.append(f"line {src.count(chr(10), 0, m.start()) + 1}: {arg[:70]}")
    assert not bad, "list with null not filtered:\n" + "\n".join(bad)


def test_missing_subtotal_is_explained():
    src = APP_JS.read_text(encoding="utf-8")
    assert "không thấy trên ảnh, nhập nếu có in" in src and "show(noSubtotal, r.subtotal == null)" in src


INDEX = APP_JS.with_name("index.html")


def test_pinned_photo_leaves_the_rows_visible():
    """Phone test, 16 Dec: the open photo hid "Tổng trên hóa đơn" and cut "Tạm tính". The panel is sized
    from the visible height (keyboard up), the last rows get room below them, and a field brought into
    view stops below the panel. Checked in a browser at 375x812, 375x420 and 414x736."""
    css, js = INDEX.read_text(encoding="utf-8"), APP_JS.read_text(encoding="utf-8")
    assert "#sums { margin-bottom: var(--photo-h, 0px); }" in css
    assert "scroll-margin-top: calc(var(--photo-h, 0px) + 8px)" in css
    assert "max-height: calc(var(--vvh, 100vh) * 0.3)" in css
    assert 'visualViewport?.addEventListener("resize", visibleHeight)' in js
    assert "<details" not in css.split("<body>")[1].split('id="step-sentence"')[0]  # no <details> panel in step 2


def test_photo_panel_appears_only_when_the_photo_can_be_drawn():
    js = APP_JS.read_text(encoding="utf-8")
    assert '$("photo-img").addEventListener("load"' in js and '$("photo-img").addEventListener("error"' in js
    assert "show($(\"photo\"), !!photoUrl)" not in js


def test_page_files_revalidate_and_carry_the_version(monkeypatch, tmp_path):
    """Phone test, 16 Dec: a browser ran the old script after the app was updated and restarted."""
    import shutil

    from fastapi.testclient import TestClient

    from aitra.app import main

    static = tmp_path / "static"
    shutil.copytree(main.STATIC, static)
    monkeypatch.setattr(main, "STATIC", static)
    client = TestClient(main.create_app())

    # before the theme script exists (S6 adds it): no route, the page and its version work as before
    if not (static / "theme.js").exists():
        v0 = main.page_version()
        assert client.get("/theme.js").status_code == 404 and client.head("/theme.js").status_code == 404
        assert f'<script src="/app.js?v={v0}"></script>' in client.get("/").text
        (static / "theme.js").write_text("document.documentElement.dataset.theme = 'auto';\n", encoding="utf-8")
        assert main.page_version() != v0
    html = (static / "index.html").read_text(encoding="utf-8")
    if '<script src="/theme.js"></script>' not in html:
        (static / "index.html").write_text(html.replace("</head>", '<script src="/theme.js"></script>\n</head>', 1), encoding="utf-8")

    page = client.get("/")
    v = main.page_version()
    assert f'<script src="/theme.js?v={v}"></script>' in page.text
    assert f'<script src="/app.js?v={v}"></script>' in page.text and client.get("/api/health").json()["page"] == v
    for path in ("/", f"/theme.js?v={v}", f"/app.js?v={v}"):
        r = client.get(path)
        assert r.headers["cache-control"] == "no-cache" and r.headers["etag"].startswith('"')
        same = client.get(path, headers={"If-None-Match": r.headers["etag"]})
        assert same.status_code == 304 and same.content == b"" and same.headers["etag"] == r.headers["etag"]
        head = client.head(path)
        assert head.status_code == 200 and head.headers["cache-control"] == "no-cache"

    # an update of the script: new version in the page and in /api/health, new ETag, full answer
    old_js = client.get("/app.js")
    (static / "app.js").write_text((static / "app.js").read_text(encoding="utf-8") + "\n// changed\n", encoding="utf-8")
    assert main.page_version() != v and f"/app.js?v={main.page_version()}" in client.get("/").text
    again = client.get("/app.js", headers={"If-None-Match": old_js.headers["etag"]})
    assert again.status_code == 200 and again.text.rstrip().endswith("// changed")
    assert client.get("/api/health").json()["page"] == main.page_version()

    # the same for the theme script
    old_theme, v1 = client.get("/theme.js"), main.page_version()
    (static / "theme.js").write_text((static / "theme.js").read_text(encoding="utf-8") + "// changed\n", encoding="utf-8")
    assert main.page_version() != v1 and f"/theme.js?v={main.page_version()}" in client.get("/").text
    again = client.get("/theme.js", headers={"If-None-Match": old_theme.headers["etag"]})
    assert again.status_code == 200 and again.text.rstrip().endswith("// changed")


def test_open_page_notices_an_update():
    js = APP_JS.read_text(encoding="utf-8")
    assert 'searchParams.get("v")' in js and "checkVersion(hlth);" in js and "checkVersion(await api(\"/api/health\"))" in js
    assert 'id="stale"' in INDEX.read_text(encoding="utf-8")


THEME_JS = APP_JS.with_name("theme.js")


def _blocks(css: str) -> dict[str, dict[str, str]]:
    """Custom properties of the three token blocks: light, chosen dark, and dark by the phone's setting."""
    def props(start: str) -> dict[str, str]:
        body = css[css.index(start) + len(start):]
        body = body[:body.index("}")]
        return dict(re.findall(r"(--[\w-]+):\s*([^;]+);", body))
    return {"light": props(":root {"), "dark": props(':root[data-theme="dark"] {'),
            "dark-auto": props(":root:not([data-theme]) {")}


def test_theme_is_applied_before_the_first_paint():
    """Theo máy / Sáng / Tối (17 Dec): the choice is applied by a same-origin script at the top of <head>,
    before the styles, so a dark page never flashes white; no inline script."""
    page = INDEX.read_text(encoding="utf-8")
    head = page.split("</head>")[0]
    assert head.index('<script src="/theme.js"></script>') < head.index("<style>")
    assert head.index('name="theme-color"') < head.index('<script src="/theme.js">')  # the script sets it
    assert re.search(r"<script>(?!</script>)", page) is None  # no inline script
    for value, label in (("auto", "Theo máy"), ("light", "Sáng"), ("dark", "Tối")):
        assert f'<input type="radio" name="theme" value="{value}">{label}</label>' in page


def test_theme_choice_is_kept_and_falls_back_to_the_phone():
    js = THEME_JS.read_text(encoding="utf-8")
    assert 'var KEY = "aitra-theme-v1";' in js and 'var CHOICES = ["auto", "light", "dark"];' in js
    assert 'return CHOICES.indexOf(v) >= 0 ? v : "auto";' in js  # missing or unknown value: Theo máy
    assert 'c === "auto" ? (media && media.matches ? "dark" : "light") : c' in js  # Theo máy follows the phone
    assert 'matchMedia("(prefers-color-scheme: dark)")' in js and 'addEventListener("change", apply)' in js
    assert "localStorage.setItem(KEY, c)" in js and js.count("localStorage") == 2
    for other in ("aitra-bill-v1", "aitra-ledger-v1", "aitra-accounts-v1"):
        assert other not in js
    app = APP_JS.read_text(encoding="utf-8")  # same rules when the laptop does not serve theme.js
    assert 'const theme = window.aitraTheme || (() => {' in app and 'KEY = "aitra-theme-v1"' in app
    assert 'CHOICES.includes(v) ? v : "auto"' in app


def test_both_themes_have_the_same_tokens_and_readable_text():
    css = INDEX.read_text(encoding="utf-8").split("</style>")[0]
    b = _blocks(css)
    assert b["dark"] == b["dark-auto"]  # chosen dark and phone dark look the same
    assert set(b["dark"]) <= set(b["light"])

    def lum(hex_: str) -> float:
        c = [int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    def ratio(a: str, b_: str) -> float:
        hi, lo = sorted((lum(a), lum(b_)), reverse=True)
        return (hi + 0.05) / (lo + 0.05)

    for name in ("light", "dark"):
        t = {**b["light"], **b[name]}
        for fg, bgs in (("--t1", ("--mica", "--card", "--card-2", "--warn-soft", "--err-soft", "--ok-soft")),
                        ("--t2", ("--mica", "--card", "--card-2", "--ctl-off")),
                        ("--accent-text", ("--card", "--card-2")), ("--warn", ("--card", "--card-2", "--warn-soft")),
                        ("--err", ("--card", "--err-soft")), ("--ok", ("--card", "--ok-soft"))):
            for bg in bgs:
                assert ratio(t[fg], t[bg]) >= 4.5, (name, fg, bg)
        assert ratio(t["--field-b"], t["--card"]) >= 3, name  # field edge
        assert ratio(t["--t1"], t["--mica"]) >= 3, name  # focus ring
    assert ".qr img { display: block; width: 100%; max-width: 280px; margin: 8px auto; background: #fff; padding: 12px;" in css


def test_plain_wording_and_one_question_for_a_bill_that_does_not_add_up():
    """M2/M9 (audit 16 Dec): short step names, plain button labels, a suspect line asked as a question,
    and a bill that does not add up asked as one caution with two choices."""
    page, js = INDEX.read_text(encoding="utf-8"), APP_JS.read_text(encoding="utf-8")
    assert re.search(r"<h2>\d ·", page) is None
    for label in (">Chia tiền</button>", ">Lưu vào sổ</button>"):
        assert label in page
    assert "chứ không phải" in js and '"Đúng, sửa"' in js
    assert 's.field === "item" && s.suggested === 0' in js  # no "→ 0 ₫" suggestion
    assert 'say(box, "warn",' in js and '"Sửa trước"' in js and '"Chia luôn"' in js
    assert "⚠" not in js and "✓" not in js  # the InfoBar icon says it


def test_fields_have_labels_and_the_photo_buttons_work_by_keyboard():
    """M7: the sentence box and the sample list have labels; the file inputs are not display:none, so Tab
    reaches them, and each sits right after its label, which shows the focus ring."""
    page = INDEX.read_text(encoding="utf-8")
    assert '<label class="field-label" for="sentence">' in page and '<label class="or" for="demo">' in page
    for id_ in ("camera", "file"):
        tag = re.search(rf'<label for="{id_}"[^>]*>[^<]*</label>\s*<input type="file" id="{id_}"[^>]*>', page)
        assert tag and 'class="file-in"' in tag.group() and "hidden" not in tag.group()
    assert ".pick label:has(+ .file-in:focus-visible)" in page
    assert "<th>Món</th><th class=\"qty\">SL</th><th class=\"amt\">Thành tiền</th>" in page


def test_ledger_puts_who_pays_whom_first():
    """M8: "Ai chuyển cho ai" opens the ledger; merging names, adding people and clearing are folded at the end."""
    ledger = INDEX.read_text(encoding="utf-8").split('id="step-ledger"')[1].split("</section>")[0]
    order = [ledger.index(f'id="{i}"') for i in ("settle", "bills", "transfers", "ledger-tools", "people", "clear-ledger")]
    assert order == sorted(order)
    assert '<details class="tools" id="ledger-tools">' in ledger
    assert 'if (pairs.length) $("ledger-tools").open = true;' in APP_JS.read_text(encoding="utf-8")


def test_step_4_edits_in_one_or_two_taps_with_undo_and_focus_kept():
    """M3 (audit 16 Dec): each dish is a card with who shares it under its name, one tap opens the names
    (named groups for screen readers); taking away the last person gives the dish back to the shared group
    instead of doing nothing; each person has a separate ✕; every change can be undone, and focus goes back
    to the same control after the redraw. The plan keeps its shape (SplitInstruction)."""
    page, js = INDEX.read_text(encoding="utf-8"), APP_JS.read_text(encoding="utf-8")
    assert '<div id="plan-undo" class="undo-bar hidden" role="status"></div>' in page
    plan = js.split("// ---------------------------------------------------------------- step 4")[1].split("async function calculate")[0]
    assert 'h("div", { class: "who", role: "group", "aria-label": label }' in plan
    assert '"data-key": `${scope}|${p}`' in plan and 'h("summary", { "data-key": `line:${i}` }' in plan
    assert '`Ai ăn ${it.name}`, a ? () => setAssignment(i, null) : null));' in plan  # last person off: back to shared
    assert 'showUndo("Món chung cần ít nhất một người.", false); return;' in plan  # the shared group never empties
    assert 'h("div", { class: "tags", role: "group", "aria-label": "Ai đi ăn" }' in plan
    assert 'h("button", { class: "icon", "aria-label": `Bỏ ${p}`' in plan
    changed = plan.split("function planChanged() {")[1].split("\n}")[0]
    assert "planUi.undo = { plan: planUi.before" in changed and "refocus(key);" in changed
    assert "planUi.before = structuredClone(plan);" in plan  # taken after each drawing
    undo = plan.split("function undoPlan() {")[1].split("\n}")[0]
    assert "state.plan = u.plan;" in undo and "dropSplit();" in undo and "refocus(u.key);" in undo
    assert "planUi.undo = null;" in js.split("function openPlan(")[1].split("\n}")[0]  # a new plan has nothing to undo


def test_sentence_can_be_written_while_the_bill_is_read():
    """M5 (audit 16 Dec): the sentence step opens as soon as the photo is sent and its button waits for the
    bill; a bill that arrives while the sentence is being written does not pull the page away from it; a read
    that fails closes the step again, keeping what was written. The draft (aitra-bill-v1) already keeps the
    sentence with the job, so a reload during the read finds it again."""
    page, js = INDEX.read_text(encoding="utf-8"), APP_JS.read_text(encoding="utf-8")
    assert '<div id="sentence-wait" class="meta" role="status"></div>' in page
    read = js.split("async function waitForRead(job) {")[1].split("\nfunction readFailed")[0]
    assert read.index("if (!job) closeBill();") < read.index("sentenceWaits(true);")
    assert 'show($("step-sentence"), false); // what was written stays' in read
    assert "if (current()) { sentenceWaits(false); readWaits(false); }" in read.split("} finally {")[1]
    waits = read.split("function sentenceWaits(on) {")[1].split("\n}")[0]
    assert 'if (on) show($("step-sentence"), true);' in waits and "btn.disabled = on;" in waits
    load = js.split("function loadReceipt(")[1].split("\n}")[0]
    assert 'if (document.activeElement === $("sentence"))' in load and 'else goTo($("step-receipt"));' in load
    assert 'sentence: $("sentence").value' in js.split("function saveBill() {")[1].split("\n}")[0]


def test_waiting_for_the_read_is_shown_without_being_read_aloud_each_second():
    """M4 (audit 16 Dec): the photo stays, the button says it is reading, the seconds and "you can turn the
    screen off" sit under it (hidden from screen readers), one status line says when it starts and ends, and
    the model-loading notice is drawn again only when its words change."""
    page, js = INDEX.read_text(encoding="utf-8"), APP_JS.read_text(encoding="utf-8")
    wait = page.split('<div id="read-wait"')[1].split("</div>\n    </div>")[0]
    assert 'aria-hidden="true"' in wait and "Có thể tắt màn hình, mở lại vẫn chạy tiếp." in wait
    assert '<div id="read-status" class="sr" role="status"></div>' in page
    read = js.split("async function waitForRead(job) {")[1].split("\nfunction readFailed")[0]
    assert '$("read-time").textContent = waitText("read", "Đang đọc hóa đơn", "thường dưới 1 phút")' in read
    assert "btn.textContent = waitText" not in read
    assert '$("read-status").textContent = "Đã đọc xong hóa đơn."' in read  # plus the backup notice, when there is one
    models = js.split("function watchModels(hlth) {")[1].split("\n}")[0]
    assert '!== [...$("model-status").children].map((l) => l.textContent).join("|")) $("model-status").replaceChildren(...lines);' in models


def test_technical_words_are_folded_away_from_the_table():
    """M6 (audit 16 Dec): engines and timings sit in "Chi tiết kỹ thuật" at the end of the page; the result
    names no engine and shows rounding only when there is some; the sample bills are behind a link."""
    page, js = INDEX.read_text(encoding="utf-8"), APP_JS.read_text(encoding="utf-8")
    tech = page.split('<details class="tech" id="tech">')[1].split("</details>")[0]
    assert page.index('id="step-ledger"') < page.index('id="tech"')
    assert '<div class="engines" id="engines"></div>' in tech and '<div id="tech-lines"></div>' in tech
    assert page.index('id="demo-open"') < page.index('<div id="demo-box" class="hidden">') < page.index('id="demo"')
    result = js.split("function renderResult(r) {")[1].split("\n}")[0]
    assert "engineLine" not in result and '(diff ? ` · làm tròn' in result
    assert 'techLine("read", engineLine("Đọc bởi", r));' in js and 'techLine("split", engineLine("Hiểu câu bởi", parse));' in js
    assert "bằng luật" not in js


def test_hand_the_phone_round_one_person_per_screen():
    """N1 (audit 16 Dec): from "Mỗi người trả", one screen per person who owes the payer (treated people and
    0 ₫ are not in the list): name, amount, the code made on the laptop (dark on white), "Đã trả" kept on this
    phone for this bill, next / back by button, swipe or arrow keys; Android's back button closes it."""
    page, js = INDEX.read_text(encoding="utf-8"), APP_JS.read_text(encoding="utf-8")
    dialog = page.split('<section id="handoff"')[1].split("</section>")[0]
    assert 'role="dialog" aria-modal="true"' in dialog and 'class="qr handoff-qr"' in dialog
    for id_ in ("handoff-close", "handoff-name", "handoff-amount", "handoff-paid", "handoff-prev", "handoff-next"):
        assert f'id="{id_}"' in dialog
    assert page.index("</main>") < page.index('<section id="handoff"')  # outside main, which is made inert
    pay = js.split("function renderPay() {")[1].split("\n}")[0]
    assert 'r.result.shares.filter((s) => s.person !== to && s.amount > 0)' in pay  # treated or 0: skipped
    assert 'onclick: () => openHandoff(owe, to, label) }, "Đưa máy cho từng người quét")' in pay
    part = js.split("// ---------------------------------------------------------------- hand the phone round")[1].split("// ------")[0]
    assert 'postJSON("/api/vietqr", { bin: a.bin, account: a.account, amount: p.amount, note: p.note })' in part
    assert 'history.pushState({ handoff: true }, "");' in part and 'window.addEventListener("popstate", () => closeHandoff(true));' in part
    assert 'document.querySelector("main").inert = true;' in part and 'document.querySelector("main").inert = false;' in part
    assert "localStorage" not in part  # the marks stay in memory, no new stored shape
    assert '"touchend"' in part and '"ArrowRight"' in part


def test_a_backup_read_or_parse_is_said_on_the_step_not_only_in_the_details():
    """Since M6 the engine lines sit in "Chi tiết kỹ thuật", so a read that fell back to the OCR reader (or a
    sentence that fell back to the rules) must be said on the step itself, in plain words without engine names,
    kept in the draft and announced once; a read by the first engine with no failed attempt shows nothing."""
    page, js = INDEX.read_text(encoding="utf-8"), APP_JS.read_text(encoding="utf-8")
    receipt = page.split('id="step-receipt"')[1].split("</section>")[0]
    sentence = page.split('id="step-sentence"')[1].split("</section>")[0]
    assert '<div id="read-fallback" class="banner warn hidden"></div>' in receipt
    assert '<div id="parse-fallback" class="banner warn hidden" role="status"></div>' in sentence
    # when: a failed attempt, or an answer from a later engine than the first of the chain (from /api/health)
    assert ("const fellBack = (kind, r) => (r?.attempts || []).some((a) => !a.ok) || "
            "(!!firstEngine[kind] && !!r?.engine && r.engine !== firstEngine[kind]);") in js
    assert "Object.assign(firstEngine, { read: hlth.readers[0]?.name ?? null, split: hlth.parsers[0]?.name ?? null });" in js
    # what: plain words, no engine names
    for text in ('"Hóa đơn này khó đọc nên app đọc bằng cách dự phòng. Tên món và số tiền có thể sai, kiểm tra lại từng dòng giúp."',
                 '"Câu này app hiểu bằng cách dự phòng, xem lại từng món giúp."'):
        assert text in js
        assert not any(w in text for w in ("VLM", "OCR", "model", "rules", "Qwen"))
    # the read: shown on the step, said once to screen readers, kept in the draft and restored
    assert '$("read-status").textContent = "Đã đọc xong hóa đơn." + (backup ? " " + READ_FALLBACK : "");' in js
    assert 'loadReceipt(r.receipt, r.check, "Đọc từ ảnh", photoUrl, backup);' in js
    load = js.split("function loadReceipt(")[1].split("\n}")[0]
    assert 'show($("read-fallback"), fallback);' in load and "readFallback: fallback" in load
    assert "job, readFallback," in js and "loadReceipt(d.receipt, d.check, d.readInfo, null, d.readFallback === true);" in js
    # a normal read, a demo bill, a bill from the ledger, or a closed bill: nothing shown
    assert "function loadReceipt(receipt, check, readInfo, photoUrl, fallback = false) {" in js
    close = js.split("function closeBill() {")[1].split("\n}")[0]
    assert 'show($("read-fallback"), false);' in close
    # the sentence: kept with the parse in the draft; one notice, not two
    plan = js.split("function openPlan(instruction, parse) {")[1].split("\n}")[0]
    assert 'parse.fallback = fellBack("split", parse);' in plan and 'show($("parse-fallback"), !!parse?.fallback);' in plan
    assert 'show($("parse-fallback"), false);' in js.split("function dropPlan() {")[1].split("\n}")[0]
    assert 'state.parse?.by_rules && !state.parse.fallback ? h("div", { class: "banner warn" }, "Câu này app chưa chắc' in js
    # the details fold keeps its engine lines
    assert 'techLine("read", engineLine("Đọc bởi", r));' in js and 'techLine("split", engineLine("Hiểu câu bởi", parse));' in js


def test_a_backup_read_whose_total_is_the_sum_of_its_lines_gets_no_green_banner():
    """The frozen OCR baseline writes total = sum(items) when it finds no total line, so its bill always
    "adds up". After a backup read the green "Tổng đã khớp" is never shown; an amber line and a marked total
    ask for a look at the photo instead, also for a draft restored after a reload (Phuoc's screen, 17 Dec)."""
    js = APP_JS.read_text(encoding="utf-8")
    check = js.split("function renderCheck() {")[1].split("\n}")[0]
    backup, green = check.index("if (c.ok && backup) {"), check.index('h("div", { class: "banner ok" }, "Tổng đã khớp.')
    assert "const backup = !!state.readFallback;" in check and backup < green
    branch = check[backup:check.index("return;", backup)]
    assert 'class: "banner warn"' in branch and "banner ok" not in branch
    assert 'const bad = backup || Math.abs(c.total_diff) > c.tolerance ? "bad" : "";' in check
    assert '"Tổng trên hóa đơn: kiểm tra lại với ảnh"' in check
    # the flag is set before the check is drawn, from the read or from the restored draft
    assert "readFallback: fallback" in js.split("function loadReceipt(")[1].split("\n}")[0]
    assert "loadReceipt(d.receipt, d.check, d.readInfo, null, d.readFallback === true);" in js
