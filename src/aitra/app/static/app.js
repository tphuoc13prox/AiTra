"use strict";
// The whole page: one bill (photo -> check -> sentence -> amounts) and the ledger of several bills.
// All money is computed by the server; this file only keeps state and draws it.

const $ = (id) => document.getElementById(id);
const nf = new Intl.NumberFormat("vi-VN");
const vnd = (n) => nf.format(Math.round(n)) + " ₫";
const vnd2 = (n) => new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 2 }).format(n) + " ₫";
const show = (el, on) => el.classList.toggle("hidden", !on);
// A step opens its own screen (one step per screen); something inside a step opens it and comes into view.
const goTo = (el, block = "start") => {
  if (nav.restoring) return; // the draft decides where the page opens
  const screen = el.closest("main > section.step");
  if (screen) openScreen(screen.id);
  if (el !== screen) el.scrollIntoView({ behavior: "smooth", block });
};

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, "");
    else if (v !== false && v != null) el.setAttribute(k, v);
  }
  for (const c of children.flat(2)) if (c != null) el.append(c);
  return el;
}

// receipt/check: the bill being worked on.
// parse: answer to the sentence (which engine, names to check), or null when filled in by hand.
// plan: the SplitInstruction shown to the user, who can correct it before any amount is computed.
// split: the amounts for this receipt and plan; dropped on any edit of either.
// accepted: the user chose to split this receipt although it does not add up.
// job: {kind: "read" | "split", id} of the work the laptop is doing for this page, or null.
// editing: id of the ledger bill being changed, or null. undo: the last deleted line.
const state = {
  receipt: null, check: null, file: null, photoUrl: null, parse: null, plan: null, split: null,
  accepted: false, editing: null, undo: null, job: null, recomputed: null, payTo: "",
};
let modelsLoading = { read: false, split: false }; // real models load in the background after the app starts
let loadSeq = 0; // a slow photo must not replace a bill opened after it
let recheckSeq = 0;
let parseSeq = 0;
let calcSeq = 0;

async function api(path, opts = {}) {
  let res;
  try { res = await fetch(path, opts); }
  catch { throw new Error("Không kết nối được máy chủ. Kiểm tra Wi-Fi rồi thử lại."); }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw apiError(res.status, body);
  }
  return body;
}
function apiError(status, body) {
  const d = body?.detail;
  const err = new Error(typeof d === "string" ? d : (Array.isArray(d) ? d.map((e) => e.msg).join("; ") : `Lỗi ${status}`));
  return Object.assign(err, { status, body });
}
const postJSON = (path, data) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Reading takes up to a minute, longer than a phone may keep one request open. So the laptop works on
// a job and the page asks for the result; no answer (locked screen, weak Wi-Fi) only means asking again.
// Sending the same thing twice gives the same job, so a lost answer to the upload is safe to repeat.
async function sendJob(path, opts) {
  for (let i = 0; ; i++) {
    try { return await api(path, opts); }
    catch (e) { if (e.status || i >= 2) throw e; }
    await sleep(1500);
  }
}

// Waits for a job. onWait(seconds, connected) is called every second. Returns the body the direct
// endpoint would give, or throws its error; e.gone: the laptop no longer knows the job. Returns null
// when current() turns false, because the user went on to something else.
async function followJob(job, current, onWait) {
  let connected = true;
  let t0 = Date.now() - job.seconds * 1000;
  const tick = setInterval(() => { if (current()) onWait(Math.round((Date.now() - t0) / 1000), connected); }, 1000);
  let wake = () => {};
  const onShow = () => { if (!document.hidden) wake(); }; // screen unlocked: ask at once
  document.addEventListener("visibilitychange", onShow);
  try {
    while (job.state !== "done") {
      if (!job.resumed) await new Promise((r) => { wake = r; setTimeout(r, 2500); });
      job.resumed = false; // after a reload, ask at once
      if (!current()) return null;
      try {
        job = await api(`/api/jobs/${job.id}`);
        connected = true;
        t0 = Date.now() - job.seconds * 1000;
      } catch (e) {
        if (e.status === 404) { e.gone = true; throw e; }
        connected = false;
      }
    }
  } finally {
    clearInterval(tick);
    document.removeEventListener("visibilitychange", onShow);
  }
  if (!current()) return null;
  if (job.status !== 200) throw apiError(job.status, job.body);
  return job.body;
}
const waitText = (kind, doing, usual) => (s, connected) =>
  !connected ? `Mất kết nối với laptop, đang thử lại… ${s} giây`
    : modelsLoading[kind] ? `Chờ nạp model… ${s} giây`
      : `${doing}… ${s} giây` + (s < 60 ? ` · ${usual}` : "");
// The first engine of each chain (from /api/health). An answer from a later one, or any failed attempt
// before it, means the backup way was used: the people at the table are told so, in plain words.
const firstEngine = { read: null, split: null };
const fellBack = (kind, r) => (r?.attempts || []).some((a) => !a.ok) || (!!firstEngine[kind] && !!r?.engine && r.engine !== firstEngine[kind]);
const READ_FALLBACK = "Hóa đơn này khó đọc nên app đọc bằng cách dự phòng. Tên món và số tiền có thể sai, kiểm tra lại từng dòng giúp.";
const PARSE_FALLBACK = "Câu này app hiểu bằng cách dự phòng, xem lại từng món giúp.";
const GONE = "Laptop không còn giữ kết quả này: app đã khởi động lại, hoặc đã quá lâu. ";

// The bill being worked on, kept on this device: a locked phone may reload the page.
const DRAFT = "aitra-bill-v1";
const DRAFT_HOURS = 12;
function saveBill() {
  try {
    if (!state.receipt && !state.job) { localStorage.removeItem(DRAFT); return; }
    const { receipt, check, plan, parse, accepted, editing, job, readFallback } = state;
    const step = STEPS.some((s) => s[0] === nav.cur) ? nav.cur : undefined; // optional; older drafts have none
    localStorage.setItem(DRAFT, JSON.stringify({ at: Date.now(), receipt, check, plan, parse, accepted, editing, job, readFallback, step,
      sentence: $("sentence").value, readInfo: $("read-info").textContent }));
  } catch { /* private mode: only a reload loses the bill */ }
}

function restoreBill() {
  let d = null;
  try { d = JSON.parse(localStorage.getItem(DRAFT)); } catch { /* damaged: start empty */ }
  if (!d || !(Date.now() - d.at < DRAFT_HOURS * 3600e3)) return null;
  nav.restoring = true;
  try {
    $("sentence").value = d.sentence || "";
    if (d.receipt) {
      state.editing = ledger.bills.some((b) => b.id === d.editing) ? d.editing : null;
      loadReceipt(d.receipt, d.check, d.readInfo, null, d.readFallback === true);
      if (d.plan) openPlan(d.plan, d.parse);
      recheck();
      state.accepted = !!d.accepted;
    }
    const job = d.job && { id: d.job.id, state: "running", resumed: true, seconds: (Date.now() - d.at) / 1000 };
    if (d.job?.kind === "read") waitForRead(job);
    else if (job && d.receipt) waitForSentence(job, !!d.accepted);
    return typeof d.step === "string" ? d.step : null; // none: the furthest step reached
  } catch (e) { // saved by another version of this page
    console.error(e);
    localStorage.removeItem(DRAFT);
    closeBill();
    return null;
  } finally {
    nav.restoring = false;
  }
}

function busy(btn, on, label) {
  if (on) { btn.dataset.label = btn.textContent; btn.disabled = true; btn.replaceChildren(h("span", { class: "spinner" }), " " + label); }
  else { btn.disabled = false; btn.textContent = btn.dataset.label; }
  if (on) btn.setAttribute("aria-busy", "true"); else btn.removeAttribute("aria-busy"); // drawn as running, not as locked
}

function showError(where, msg) {
  where.replaceChildren(h("div", { class: "banner err" }, msg));
}

// Money field: shown as 150.000, typed separators are ignored, focus selects all to overtype.
function moneyInput(value, onchange, attrs = {}) {
  const fmt = (v) => (v == null ? "" : nf.format(v));
  return h("input", {
    type: "text", inputmode: "numeric", autocomplete: "off", maxlength: "15", value: fmt(value),
    onfocus: (e) => e.target.select(),
    onchange: (e) => {
      const digits = e.target.value.replace(/\D/g, "").slice(0, 12);
      const v = digits === "" ? null : Number(digits);
      e.target.value = fmt(v);
      onchange(v);
    },
    ...attrs,
  });
}

// ---------------------------------------------------------------- step 1: photo
// The photo shown on this phone is a smaller copy, turned as the camera meant: a 12 MP camera photo is
// about 48 MB once drawn, which a phone may drop and not draw again (an empty box), and the copy is kept
// as data, so it does not depend on an object URL staying alive. The laptop still gets the photo itself.
const SHOW_PX = 2000;
let photoSeq = 0;
async function displayCopy(file) {
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const k = Math.min(1, SHOW_PX / Math.max(bmp.width, bmp.height));
    const c = document.createElement("canvas");
    c.width = Math.round(bmp.width * k);
    c.height = Math.round(bmp.height * k);
    c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
    bmp.close?.();
    return c.toDataURL("image/jpeg", 0.85);
  } catch { return null; } // a type this browser cannot draw: the photo itself is shown, as before
}

function setPhoto(file) {
  const seq = ++photoSeq;
  if (state.photoUrl?.startsWith("blob:")) URL.revokeObjectURL(state.photoUrl);
  state.file = file || null;
  state.photoUrl = file ? URL.createObjectURL(file) : null; // at once; replaced by the copy when it is ready
  $("read-btn").disabled = !file;
  if (file) $("preview").src = state.photoUrl;
  else { $("preview").removeAttribute("src"); $("file").value = ""; $("camera").value = ""; }
  show($("preview"), !!file);
  show($("upload-hint"), !file);
  if (file) displayCopy(file).then((copy) => {
    if (!copy || seq !== photoSeq) return;
    const old = state.photoUrl;
    state.photoUrl = copy;
    $("preview").src = copy;
    if ($("photo-img").getAttribute("src") === old) $("photo-img").src = copy;
    URL.revokeObjectURL(old);
  });
}

// What the file is, from its first bytes (same rules as aitra.app.photo_type on the laptop): the name
// and the type a phone gives are not reliable, and the "accept" list of an input is only a hint.
const HEIF_BRANDS = new Set(["heic", "heix", "hevc", "hevx", "heim", "heis", "hevm", "hevs", "mif1", "msf1"]);
const AVIF_BRANDS = new Set(["avif", "avis"]);
const PHOTO_TYPES = new Set(["jpeg", "png", "webp"]);
async function photoKind(file) {
  const b = new Uint8Array(await file.slice(0, 16).arrayBuffer());
  const s = (i, n) => String.fromCharCode(...b.slice(i, i + n));
  if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return "jpeg";
  if (s(0, 8) === "\x89PNG\r\n\x1a\n") return "png";
  if (s(0, 4) === "RIFF" && s(8, 4) === "WEBP") return "webp";
  if (s(4, 4) === "ftyp") {
    const brand = s(8, 4).toLowerCase();
    return HEIF_BRANDS.has(brand) ? "heic" : AVIF_BRANDS.has(brand) ? "avif" : "other";
  }
  return "other";
}
const HEIC_MESSAGE = "Ảnh này là HEIC/HEIF, app chưa đọc được. Bấm “Chụp ảnh” để chụp thẳng, hoặc chọn một ảnh JPG/PNG.";
const OTHER_MESSAGE = "File này không phải ảnh JPG, PNG hoặc WebP, app chưa đọc được. Bấm “Chụp ảnh” để chụp thẳng.";

// Both inputs, camera and gallery, end here.
async function pickPhoto(e) {
  const file = e.target.files[0];
  e.target.value = ""; // the same photo can be picked again
  if (!file) return;
  let kind;
  try { kind = await photoKind(file); } catch { kind = "other"; }
  const msg = PHOTO_TYPES.has(kind) ? "" : kind === "heic" ? HEIC_MESSAGE : OTHER_MESSAGE;
  $("photo-msg").textContent = msg;
  show($("photo-msg"), !!msg);
  if (!msg) setPhoto(file);
}
$("file").addEventListener("change", pickPhoto);
$("camera").addEventListener("change", pickPhoto);

// Shows that the models are loading, or which one could not be loaded; asks again until that is settled.
function watchModels(hlth) {
  const has = (es, state) => es.some((e) => e.state === state);
  const parts = [["đọc hóa đơn", hlth.readers], ["hiểu câu", hlth.parsers]];
  const loading = parts.filter(([, es]) => has(es, "loading")).map(([what]) => what);
  modelsLoading = { read: has(hlth.readers, "loading"), split: has(hlth.parsers, "loading") };
  const lines = [];
  if (loading.length) {
    lines.push(h("div", { class: "banner warn" }, h("span", { class: "spinner" }), ` Đang nạp model ${loading.join(" và ")}, khoảng nửa phút. ` + (modelsLoading.read ? "Cứ chọn ảnh trước, app sẽ đọc ngay khi nạp xong." : "Bạn cứ dùng tiếp.")));
  }
  if (has(hlth.readers, "failed")) {
    const next = hlth.readers.filter((e) => e.state !== "failed").map((e) => e.name);
    lines.push(h("div", { class: "banner err" }, "Không nạp được model đọc hóa đơn. "
      + (next.length ? "Ảnh sẽ được đọc bằng cách dự phòng, dễ sai hơn." : "Hãy nhập tay, hoặc xem lỗi trong cửa sổ PowerShell trên laptop.")));
  }
  if (has(hlth.parsers, "failed")) {
    lines.push(h("div", { class: "banner err" }, "Không nạp được model hiểu câu. App sẽ hiểu câu theo cách đơn giản hơn, nhớ xem lại từng món."));
  }
  // asked again every 2 seconds: drawn again only when the words change, so it is not read aloud each time
  if (lines.map((l) => l.textContent).join("|") !== [...$("model-status").children].map((l) => l.textContent).join("|")) $("model-status").replaceChildren(...lines);
  show($("model-status"), lines.length > 0);
  if (loading.length) setTimeout(() => api("/api/health").then(watchModels, () => watchModels(hlth)), 2000);
}

$("read-btn").addEventListener("click", () => {
  if (state.file) waitForRead(null);
});

// job: one to pick up again after a reload, or null to send the chosen photo.
async function waitForRead(job) {
  const btn = $("read-btn");
  if (btn.dataset.busy) return;
  btn.dataset.busy = "1";
  const seq = ++loadSeq;
  const current = () => seq === loadSeq;
  if (!job) closeBill(); // the previous bill must not stay on screen if this read fails
  const file = job ? null : state.file; // the photo shown with the bill is taken when the bill comes back
  busy(btn, true, "Đang đọc…");
  readWaits(true);
  sentenceWaits(true); // the sentence can be written while the bill is read
  try {
    if (!job) {
      const fd = new FormData();
      fd.append("image", state.file);
      job = await sendJob("/api/jobs/read", { method: "POST", body: fd });
      if (!current()) return;
    }
    state.job = { kind: "read", id: job.id };
    saveBill();
    const r = await followJob(job, current, (s, ok) => { $("read-time").textContent = waitText("read", "Đang đọc hóa đơn", "thường dưới 1 phút")(s, ok); });
    if (!r) return;
    state.job = null;
    const backup = fellBack("read", r);
    $("read-status").textContent = "Đã đọc xong hóa đơn." + (backup ? " " + READ_FALLBACK : "");
    techLine("read", engineLine("Đọc bởi", r));
    loadReceipt(r.receipt, r.check, "Đọc từ ảnh", file && file === state.file ? state.photoUrl : null, backup);
  } catch (e) {
    if (!current()) return;
    state.job = null;
    saveBill();
    show($("step-sentence"), false); // what was written stays in the box for the next try
    if (e.gone) readFailed(GONE + (state.file ? "" : "Hãy chụp hoặc chọn lại ảnh."), state.file
      ? ["Gửi lại ảnh", () => waitForRead(null)] : ["Chọn lại ảnh", () => goTo($("step-photo"))]);
    else readFailed(e.message);
  } finally {
    delete btn.dataset.busy;
    busy(btn, false);
    btn.disabled = !state.file;
    if (current()) { sentenceWaits(false); readWaits(false); }
  }
}

// While the bill is read: the photo stays, the seconds count under the button (not read aloud each second),
// and one status line says when it starts; the end is said by whoever shows the result.
function readWaits(on) {
  show($("read-wait"), on);
  show($("wait-to-sentence"), on);
  if (on) { $("read-time").textContent = "Đang gửi ảnh…"; $("read-status").textContent = "Đang đọc hóa đơn, thường dưới 1 phút."; }
  renderScreens(); // the step indicator says the bill is being read
}

// While the bill is read: the sentence step is open, its button waits for the bill.
const SENTENCE_WAIT = "Viết câu trong lúc chờ, đọc xong là chia được ngay.";
function sentenceWaits(on) {
  const btn = $("split-btn"), note = $("sentence-wait");
  if (on) show($("step-sentence"), true);
  btn.disabled = on;
  btn.textContent = on ? "Chờ đọc xong hóa đơn…" : "Chia tiền";
  if (on) note.textContent = SENTENCE_WAIT;
  else if (note.textContent === SENTENCE_WAIT) note.textContent = "";
}

function readFailed(msg, retry) {
  show($("step-receipt"), true);
  show($("receipt-table"), false);
  show($("suggest"), false);
  show($("undo"), false);
  $("sums").replaceChildren();
  $("read-info").textContent = "";
  $("check-banner").replaceChildren(
    h("div", { class: "banner err" }, msg),
    retry ? h("button", { style: "margin-right:8px", onclick: retry[1] }, retry[0]) : "",
    h("button", { class: "secondary", onclick: () => {
      loadReceipt({ items: [{ name: "Món 1", quantity: 1, unit_price: null, amount: 0 }], total: 0 }, null, "Nhập tay", state.photoUrl);
      recheck();
    } }, "Nhập tay"),
  );
  goTo($("step-receipt"));
}

$("demo-open").addEventListener("click", (e) => {
  const open = $("demo-box").classList.contains("hidden");
  show($("demo-box"), open);
  e.currentTarget.setAttribute("aria-expanded", String(open));
  if (open) $("demo").focus();
});

$("demo-btn").addEventListener("click", async () => {
  const seq = ++loadSeq;
  const r = await api(`/api/demo/${encodeURIComponent($("demo").value)}`);
  if (seq !== loadSeq) return;
  closeBill();
  loadReceipt(r.receipt, r.check, "Hóa đơn mẫu", null);
});

// ---------------------------------------------------------------- step 2: check and fix
const tag = (n) => (n === "stub" ? "mẫu (stub)" : n.includes(":") ? n.split(":")[0].split(".").pop() : n);

// "Đọc bởi ocr (dự phòng: vlm lỗi) · 1234 ms": which engine answered, and any that failed first.
// Engine and timing lines go to "Chi tiết kỹ thuật" at the end of the page, not to the people at the table.
const techLines = {};
function techLine(kind, text) {
  techLines[kind] = text;
  $("tech-lines").replaceChildren(...Object.values(techLines).map((t) => h("div", {}, t)));
}

function engineLine(label, r) {
  const failed = (r.attempts || []).filter((a) => !a.ok).map((a) => a.engine);
  const ms = Object.entries(r.timings_ms || {}).filter(([k, v]) => k !== "load" && v > 0)
    .map(([, v]) => v).reduce((a, b) => a + b, 0);
  return `${label} ${tag(r.engine)}` + (failed.length ? ` (dự phòng: ${failed.map(tag).join(", ")} lỗi)` : "")
    + ` · ${Math.round(ms)} ms` + (r.timings_ms?.load ? ` (nạp model ${Math.round(r.timings_ms.load)} ms)` : "");
}

function closeBill() {
  recheckSeq++;
  Object.assign(state, { receipt: null, check: null, editing: null, undo: null, job: null, recomputed: null, readFallback: false });
  show($("read-fallback"), false);
  dropPlan();
  for (const id of ["step-receipt", "step-sentence"]) show($(id), false);
  $("sentence-wait").textContent = "";
}

// fallback: the photo was read the backup way (kept in the draft, and said on screen)
function loadReceipt(receipt, check, readInfo, photoUrl, fallback = false) {
  Object.assign(state, { receipt, check, undo: null, recomputed: null, readFallback: fallback });
  $("read-fallback").textContent = fallback ? READ_FALLBACK : "";
  show($("read-fallback"), fallback);
  dropPlan();
  $("read-info").textContent = readInfo || "";
  billPhoto(photoUrl, readInfo === "Đọc từ ảnh" ? PHOTO_GONE : NO_PHOTO);
  for (const id of ["receipt-table", "step-receipt", "step-sentence"]) show($(id), true);
  renderChips();
  renderReceipt();
  saveBill();
  // M5: someone writing the sentence (or further on) stays where they are and is told
  if (nav.cur === "step-photo" || nav.cur === "step-ledger") goTo($("step-receipt"));
  else if (nav.cur !== "step-receipt" && !nav.restoring) {
    if (nav.cur === "step-sentence") $("sentence-wait").textContent = "Đã đọc xong hóa đơn. Viết xong câu thì bấm Chia tiền.";
    toast("Đã đọc xong hóa đơn. Xem lại ở bước Hóa đơn.");
  }
}

// ---------------------------------------------------------------- the photo to compare
// Beside the steps, never inside them: the left pane on a wide screen, a sheet from the left on a phone
// ("Xem ảnh"). It shows the photo of the bill being worked on for as long as that bill is open; after a
// reload there is no photo (it is never stored), and the pane says so instead of showing an empty box.
const PHOTO_GONE = "Ảnh không còn sau khi tải lại trang.";
const NO_PHOTO = "Hóa đơn này không có ảnh.";
const PHOTO_STEPS = ["step-receipt", "step-sentence", "step-plan"];
const wide = window.matchMedia("(min-width: 900px)");

function billPhoto(url, none) {
  const img = $("photo-img");
  img.classList.remove("zoom");
  $("photo-zoom").setAttribute("aria-pressed", "false");
  $("photo-zoom").textContent = "Phóng to";
  if (url) {
    if (img.getAttribute("src") !== url) img.src = url;
    show(img, true);
    show($("photo-none"), false);
    show($("photo-zoom"), true);
  } else {
    img.removeAttribute("src");
    show(img, false);
    $("photo-none").textContent = none || NO_PHOTO;
    show($("photo-none"), true);
    show($("photo-zoom"), false);
  }
}
function zoomPhoto(on = !$("photo-img").classList.contains("zoom")) {
  $("photo-img").classList.toggle("zoom", on);
  $("photo-zoom").setAttribute("aria-pressed", String(on));
  $("photo-zoom").textContent = on ? "Vừa khung" : "Phóng to";
}
$("photo-img").addEventListener("click", () => zoomPhoto());
$("photo-zoom").addEventListener("click", () => zoomPhoto());
$("photo-img").addEventListener("error", () => { if ($("photo-img").getAttribute("src")) billPhoto(null, "Không mở được ảnh này để xem."); });

const sheetOpen = () => $("photo").classList.contains("open");
function openSheet() {
  if (sheetOpen() || wide.matches) return;
  $("photo").classList.add("open");
  show($("scrim"), true);
  document.querySelector("main").inert = true;
  $("photo-toggle").setAttribute("aria-expanded", "true");
  history.pushState({ sheet: true, screen: nav.cur, n: nav.n }, "");
  $("photo-close").focus();
}
function closeSheet(fromHistory = false) {
  if (!sheetOpen()) return;
  $("photo").classList.remove("open");
  show($("scrim"), false);
  document.querySelector("main").inert = false;
  $("photo-toggle").setAttribute("aria-expanded", "false");
  if (!fromHistory && history.state?.sheet) history.back();
  if (!$("photo-toggle").classList.contains("hidden")) $("photo-toggle").focus({ preventScroll: true });
}
$("photo-toggle").addEventListener("click", openSheet);
$("photo-close").addEventListener("click", () => closeSheet());
$("scrim").addEventListener("click", () => closeSheet());
$("photo").addEventListener("keydown", (e) => { if (e.key === "Escape") closeSheet(); });
{ // swipe the sheet back to the left (not while the photo is zoomed: then a swipe moves the photo)
  let x0 = null, y0 = 0;
  $("photo").addEventListener("touchstart", (e) => { x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; }, { passive: true });
  $("photo").addEventListener("touchend", (e) => {
    if (x0 == null) return;
    const dx = e.changedTouches[0].clientX - x0, dy = e.changedTouches[0].clientY - y0;
    x0 = null;
    if (dx < -70 && Math.abs(dx) > 1.5 * Math.abs(dy) && !$("photo-img").classList.contains("zoom")) closeSheet();
  });
}
wide.addEventListener("change", () => { closeSheet(); renderScreens(); });

// ---------------------------------------------------------------- one step per screen
// Ảnh hóa đơn → Hóa đơn → Ai ăn gì? → Chia món → Mỗi người trả, and "Sổ" as a screen of its own.
// A step not reached yet stays .hidden (as before) and cannot be opened. Each step opened is an entry in
// the browser history, so "Quay lại", the browser's back and Android's back all go one step back.
const STEPS = [["step-photo", "Ảnh hóa đơn"], ["step-receipt", "Hóa đơn"], ["step-sentence", "Ai ăn gì?"],
  ["step-plan", "Chia món"], ["step-result", "Mỗi người trả"]];
const SCREENS = [...STEPS.map((s) => s[0]), "step-ledger"];
const screenName = (id) => STEPS.find((s) => s[0] === id)?.[1] ?? "Sổ";
const nav = { cur: "step-photo", n: 0, trail: ["step-photo"], restoring: false };
const reached = (id) => !$(id).classList.contains("hidden");

function openScreen(id, how = "push") {
  if (!SCREENS.includes(id) || !reached(id)) return;
  if (id === nav.cur && how === "push") return;
  closeSheet(true);
  if (how === "push") {
    const back = nav.trail.lastIndexOf(id, nav.n - 1); // an earlier entry for it: go back there instead
    if (back >= 0 && nav.trail.slice(back + 1, nav.n + 1).every((s) => SCREENS.indexOf(s) > SCREENS.indexOf(id))) {
      history.go(back - nav.n);
      return;
    }
    nav.n += 1;
    nav.trail.length = nav.n;
    nav.trail.push(id);
    history.pushState({ screen: id, n: nav.n }, "");
  } else {
    nav.trail[nav.n] = id;
    history.replaceState({ screen: id, n: nav.n }, "");
  }
  showScreen(id);
}

function showScreen(id) {
  const moved = id !== nav.cur;
  nav.cur = id;
  renderScreens();
  if (!moved) return;
  window.scrollTo(0, 0);
  const head = $(id).querySelector("h2");
  head.tabIndex = -1;
  head.focus({ preventScroll: true });
  const i = STEPS.findIndex((s) => s[0] === id);
  $("step-live").textContent = i >= 0 ? `Bước ${i + 1}/${STEPS.length}: ${screenName(id)}` : "Sổ";
  saveBill();
}

function renderScreens() {
  for (const id of SCREENS) $(id).classList.toggle("current", id === nav.cur);
  const i = STEPS.findIndex((s) => s[0] === nav.cur);
  const reading = !$("read-wait").classList.contains("hidden");
  $("step-now").replaceChildren(...(i >= 0
    ? [`Bước ${i + 1}/${STEPS.length} · `, h("b", {}, screenName(nav.cur)), reading && i !== 0 ? " · đang đọc hóa đơn…" : ""]
    : [h("b", {}, "Sổ")]));
  $("step-pips").replaceChildren(...STEPS.map(([id, name], k) => {
    const can = reached(id) && id !== nav.cur;
    const label = `Bước ${k + 1}: ${name}` + (id === nav.cur ? " (đang xem)" : reached(id) ? "" : (k === 1 && reading ? " (đang đọc)" : " (chưa tới)"));
    return h("li", {}, h("button", {
      class: [reached(id) && k < Math.max(i, 0) ? "done" : "", k === 1 && reading ? "reading" : ""].join(" ").trim(),
      "aria-label": label, "aria-current": id === nav.cur ? "step" : null, disabled: !can && id !== nav.cur,
      onclick: () => openScreen(id) }, h("span")));
  }));
  show($("stepper"), i >= 0); // "Sổ" is not a step of the bill: its own heading says where you are
  show($("back-btn"), nav.cur !== "step-photo");
  show($("ledger-btn"), reached("step-ledger"));
  if (nav.cur === "step-ledger") $("ledger-btn").setAttribute("aria-current", "page"); else $("ledger-btn").removeAttribute("aria-current");
  const pane = PHOTO_STEPS.includes(nav.cur);
  document.body.classList.toggle("with-photo", pane && wide.matches);
  show($("photo-toggle"), pane && !wide.matches);
  if (!pane) closeSheet();
}

// One step back: the browser's history when this page made the entry, otherwise the step before.
function stepBack() {
  if (history.state?.screen && nav.n > 0) { history.back(); return; }
  const i = SCREENS.indexOf(nav.cur);
  const before = nav.cur === "step-ledger" ? [...STEPS].reverse().find(([id]) => reached(id))?.[0]
    : SCREENS.slice(0, i).reverse().find(reached);
  if (before) openScreen(before, "replace");
}
$("back-btn").addEventListener("click", stepBack);
$("ledger-btn").addEventListener("click", () => openScreen("step-ledger"));
$("to-sentence").addEventListener("click", () => openScreen("step-sentence"));
$("wait-to-sentence").addEventListener("click", () => { openScreen("step-sentence"); $("sentence").focus(); });

window.addEventListener("popstate", (e) => {
  const s = e.state;
  if (sheetOpen()) closeSheet(true);
  if (s?.handoff) return;
  nav.n = s?.n ?? 0;
  // an entry for a step of a bill that has since been saved or dropped: straight back to the first step
  if (s?.screen && !reached(s.screen) && nav.n > 0) { history.go(-nav.n); return; }
  const id = s?.screen && reached(s.screen) ? s.screen : "step-photo";
  nav.trail[nav.n] = id;
  if (id !== nav.cur) showScreen(id);
});

// A step that closes while it is on screen (a new read, a sentence that no longer fits): the nearest
// step before it that is still open is shown instead.
const stepsWatch = new MutationObserver(() => {
  if (!reached(nav.cur)) {
    const i = SCREENS.indexOf(nav.cur);
    openScreen(nav.cur === "step-ledger" ? "step-photo" : SCREENS.slice(0, i).reverse().find(reached) || "step-photo", "replace");
  } else renderScreens();
});
for (const id of SCREENS) stepsWatch.observe($(id), { attributes: true, attributeFilter: ["class"] });

// Where the page opens: the step kept with the bill, or the furthest one reached; each step before it
// gets an entry, so back walks the steps.
function startScreens(want) {
  const open = STEPS.map((s) => s[0]).filter(reached);
  const to = want && reached(want) ? want : open[open.length - 1];
  history.replaceState({ screen: "step-photo", n: 0 }, "");
  nav.trail = ["step-photo"];
  nav.n = 0;
  for (const id of open.slice(1, open.indexOf(to) + 1)) {
    nav.n += 1;
    nav.trail.push(id);
    history.pushState({ screen: id, n: nav.n }, "");
  }
  nav.cur = "";
  showScreen(to);
  if (to === "step-photo") window.scrollTo(0, 0);
}

let toastTimer = 0;
function toast(text) {
  $("toast").textContent = text;
  show($("toast"), true);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => show($("toast"), false), 5000);
}

// A new sentence or another bill: the assignment no longer belongs to it.
function dropPlan() {
  parseSeq++;
  if (state.job?.kind === "split") state.job = null;
  Object.assign(state, { parse: null, plan: null, accepted: false });
  show($("sentence-msg"), false);
  show($("parse-fallback"), false);
  show($("step-plan"), false);
  dropSplit();
}

// An edit of the bill or the assignment makes the amounts on screen out of date: hide them.
function dropSplit() {
  calcSeq++;
  state.split = null;
  show($("calc-msg"), false);
  show($("step-result"), false);
  saveBill();
}

const FIELD_LABELS = {
  subtotal: "Tạm tính", discount: "Giảm giá", service_fee: "Phí phục vụ", vat: "VAT", total: "Tổng cộng",
  vat_included: "VAT đã gồm trong giá", missing_item: "Dòng bị thiếu",
};

function suspectText(s) {
  const r = state.receipt;
  if (s.field === "item") return `${r.items[s.index].name} là ${vnd(s.suggested)} chứ không phải ${vnd(s.current)}?`;
  if (s.field === "missing_item") return `Có thể thiếu một dòng trị giá ${vnd(s.suggested)}.`;
  if (s.field === "vat_included") return s.suggested ? "Có thể VAT đã gồm trong giá món?" : "Có thể VAT chưa gồm trong giá món (phải cộng thêm)?";
  return `${FIELD_LABELS[s.field]} là ${vnd(s.suggested)} chứ không phải ${vnd(s.current ?? 0)}?`;
}

function applySuspect(s) {
  const r = state.receipt;
  if (s.field === "item") r.items[s.index].amount = s.suggested;
  else if (s.field === "missing_item") r.items.push({ name: "(dòng chưa đọc được)", quantity: 1, unit_price: null, amount: s.suggested });
  else r[s.field] = s.suggested;
  renderReceipt();
  recheck();
}

function mismatchText(c) {
  const parts = [];
  if (c.subtotal_diff !== null && Math.abs(c.subtotal_diff) > c.tolerance) parts.push(`tạm tính lệch ${vnd(Math.abs(c.subtotal_diff))}`);
  if (Math.abs(c.total_diff) > c.tolerance) parts.push(`tổng cộng lệch ${vnd(Math.abs(c.total_diff))}`);
  return parts.join(", ");
}

// Banner, suggestion, highlights and sums. Leaves the input fields alone, so the keyboard stays
// open when the user goes from one field to the next while the check runs.
function renderCheck() {
  const c = state.check;
  const r = state.receipt;
  const rows = [...$("items").querySelectorAll("tr.line")];
  document.querySelectorAll("#receipt-table tr.hint").forEach((el) => el.remove());
  document.querySelectorAll("#receipt-table tr.suspect").forEach((el) => el.classList.remove("suspect"));
  show($("suggest"), false);
  if (!c) { $("check-banner").replaceChildren(); $("sums").replaceChildren(); return; }

  // A line whose amount is lower only by the discount attached to it is not misread.
  const warnings = c.line_warnings.filter((i) => {
    const it = r.items[i];
    return !(it?.attached && it.unit_price != null && Math.round(it.quantity * it.unit_price) === it.amount + it.attached);
  });
  for (const i of warnings) renderLineHint(i, rows[i]);
  renderLineNotes(rows);

  // A backup read may write the sum of its lines as the total when it finds none, so "it adds up"
  // proves nothing then: no green banner, and the total is marked to be compared with the photo.
  const backup = !!state.readFallback;
  const bad = backup || Math.abs(c.total_diff) > c.tolerance ? "bad" : "";
  $("sums").replaceChildren(
    h("span", {}, "Cộng các món"), h("span", {}, vnd(c.items_sum)),
    h("span", {}, "Tính ra phải trả"), h("span", {}, vnd(c.computed_total)),
    h("span", { class: bad }, backup ? "Tổng trên hóa đơn: kiểm tra lại với ảnh" : "Tổng trên hóa đơn"), h("span", { class: bad }, vnd(r.total)),
  );

  if (c.ok && backup) {
    $("check-banner").replaceChildren(h("div", { class: "banner warn" }, "Chưa chắc tổng đã đúng: so tổng trên hóa đơn và từng dòng với ảnh."));
    return;
  }
  if (c.ok) {
    const n = warnings.length;
    $("check-banner").replaceChildren(n
      ? h("div", { class: "banner warn" }, `Tổng đã khớp, nhưng ${n} dòng có số lượng × đơn giá không ra thành tiền.`)
      : h("div", { class: "banner ok" }, "Tổng đã khớp. Nhìn lại số lượng với ảnh cho chắc."));
    return;
  }
  const suspects = c.suspects.filter((s) => !(s.field === "item" && s.suggested === 0)); // "→ 0 ₫" is no help
  const top = suspects[0];
  const advice = top && top.full_fix ? "Có một dòng đọc sai, gợi ý ở dưới."
    : "Có thể sai nhiều chỗ: so từng dòng với ảnh, hoặc chụp lại cho rõ.";
  $("check-banner").replaceChildren(h("div", { class: "banner warn" }, h("b", {}, `Hóa đơn chưa khớp: ${mismatchText(c)}. `), advice));
  if (!top) return;
  if (top.field === "item") rows[top.index]?.classList.add("suspect");
  else $("totals").querySelector(`tr[data-field="${top.field === "vat_included" ? "vat" : top.field}"]`)?.classList.add("suspect");
  $("suggest").replaceChildren(
    h("p", {}, suspectText(top)),
    h("div", { class: "row" },
      h("button", { class: "small", onclick: () => applySuspect(top) }, "Đúng, sửa"),
      suspects.slice(1, 3).map((s) => h("button", { class: "secondary small", onclick: () => applySuspect(s), title: suspectText(s) },
        s.field === "item" ? `Hay “${r.items[s.index].name}” ${vnd(s.suggested)}?` : `Hay ${FIELD_LABELS[s.field]}?`)),
    ),
  );
  show($("suggest"), true);
}

// Quantity x unit price does not give the line amount: one of them was misread.
function renderLineHint(i, row) {
  const it = state.receipt.items[i];
  if (!row || !it || it.unit_price == null) return;
  const expected = Math.round(it.quantity * it.unit_price);
  const qty = it.unit_price > 0 ? it.amount / it.unit_price : 0;
  const fix = (fn) => () => { fn(); renderReceipt(); recheck(); };
  row.after(h("tr", { class: "hint" }, h("td", { colspan: "4" },
    `${nf.format(it.quantity)} × ${nf.format(it.unit_price)} = ${nf.format(expected)}, không phải ${nf.format(it.amount)}. `,
    h("button", { class: "link", onclick: fix(() => { it.amount = expected; }) }, "Sửa tiền"),
    Number.isInteger(qty) && qty > 0 ? h("button", { class: "link", onclick: fix(() => { it.quantity = qty; }) }, `Sửa SL thành ${qty}`) : null,
    h("button", { class: "link", onclick: fix(() => { it.unit_price = null; }) }, "Bỏ qua"))));
}

// Facts about a line the user should see: a discount attached to it, an amount recomputed from the quantity.
function renderLineNotes(rows) {
  const r = state.receipt;
  const note = (row, ...content) => row?.after(h("tr", { class: "hint info" }, h("td", { colspan: "4" }, ...content)));
  r.items.forEach((it, i) => {
    if (it.attached) note(rows[i], `Đã trừ ${vnd(it.attached)} giảm giá của riêng món này. `,
      h("button", { class: "link", onclick: () => moveDiscount(i, it.attached, true) }, "Bỏ gắn"));
  });
  const rc = state.recomputed;
  const i = rc ? r.items.indexOf(rc.item) : -1;
  if (i >= 0 && rc.item.amount === rc.to) {
    const it = rc.item;
    note(rows[i], `Thành tiền tính lại theo số lượng: ${nf.format(it.quantity)} × ${nf.format(rc.unit)}`,
      it.attached ? ` − ${nf.format(it.attached)}` : "", ` = ${nf.format(it.amount)} (trước là ${nf.format(rc.from)}). `,
      h("button", { class: "link", onclick: () => { it.amount = rc.from; state.recomputed = null; renderReceipt(); recheck(); } }, `Giữ ${nf.format(rc.from)}`));
  }
}

// Move part of the bill's discount onto one line, or back. The laptop does the arithmetic (aitra.receipt_edit).
async function moveDiscount(i, amount, detach) {
  const r = state.receipt;
  const marks = r.items.map((it) => it.attached || 0);
  let moved;
  try {
    moved = await postJSON("/api/discount", { receipt: r, item: i, amount, detach });
  } catch (e) { showError($("check-banner"), e.message); return; }
  if (state.receipt !== r) return; // another bill was opened meanwhile
  marks[i] += detach ? -amount : amount;
  moved.items.forEach((it, k) => { if (marks[k] > 0) it.attached = marks[k]; });
  Object.assign(r, moved);
  state.recomputed = null;
  renderReceipt();
  recheck();
}

function deleteLine(i) {
  state.undo = { index: i, item: state.receipt.items.splice(i, 1)[0], owners: state.plan && assignmentOf(i) };
  if (state.plan) {
    const keep = (k) => k !== i;
    const move = (k) => (k > i ? k - 1 : k);
    state.plan.assignments = state.plan.assignments.filter((a) => keep(a.item)).map((a) => ({ ...a, item: move(a.item) }));
    state.plan.treats = state.plan.treats.map((t) => (t.items ? { ...t, items: t.items.filter(keep).map(move) } : t))
      .filter((t) => !t.items || t.items.length);
  }
  state.check = null; // its line numbers are out of date
  renderReceipt();
  recheck();
}

function undoDelete() {
  const { index, item, owners } = state.undo;
  state.receipt.items.splice(index, 0, item);
  if (state.plan) {
    const move = (k) => (k >= index ? k + 1 : k);
    state.plan.assignments = state.plan.assignments.map((a) => ({ ...a, item: move(a.item) }));
    state.plan.treats = state.plan.treats.map((t) => (t.items ? { ...t, items: t.items.map(move) } : t));
    if (owners && owners.people.every((p) => state.plan.people.includes(p))) state.plan.assignments.push(owners);
  }
  state.undo = null;
  state.check = null;
  renderReceipt();
  recheck();
}

function addLine() {
  state.receipt.items.push({ name: "Món mới", quantity: 1, unit_price: null, amount: 0 });
  renderReceipt();
  const name = [...$("items").querySelectorAll("tr.line")].pop().querySelector("input");
  name.focus();
  name.select();
  recheck();
}

// A new quantity changes the amount when the line had a price per unit: printed and matching, or
// amount ÷ quantity a whole number of đồng. A line that did not match is left alone: the user is
// probably fixing a misread quantity.
function changeQuantity(it, q, row) {
  const base = it.amount + (it.attached || 0);
  const unit = it.unit_price != null ? (Math.round(it.quantity * it.unit_price) === base ? it.unit_price : null)
    : (base > 0 && Number.isInteger(base / it.quantity) ? base / it.quantity : null);
  it.quantity = q;
  if (unit == null) return;
  const to = Math.round(q * unit) - (it.attached || 0);
  if (to < 0 || to === it.amount) return;
  state.recomputed = { item: it, from: it.amount, to, unit };
  it.amount = to;
  const amt = row?.querySelector("td.amt input");
  if (amt) amt.value = nf.format(to); // in place: the keyboard may already be on the next field
}

function renderReceipt() {
  const r = state.receipt;
  const only = r.items.length === 1; // a receipt needs at least one line
  const qtyText = (it) => String(it.quantity).replace(".", ",");
  $("items").replaceChildren(
    ...r.items.map((it, i) => h("tr", { class: "line" },
      h("td", {}, h("input", { value: it.name, "aria-label": "Tên món", onchange: (e) => {
        it.name = e.target.value.trim() || "?";
        e.target.value = it.name;
        recheck();
      } })),
      h("td", { class: "qty" }, h("input", { value: qtyText(it), inputmode: "decimal", "aria-label": "Số lượng",
        onfocus: (e) => e.target.select(),
        onchange: (e) => {
          const q = Number(e.target.value.replace(",", "."));
          if (q > 0 && Number.isFinite(q) && q !== it.quantity) changeQuantity(it, q, e.target.closest("tr"));
          e.target.value = qtyText(it);
          recheck();
        } })),
      h("td", { class: "amt" }, moneyInput(it.amount, (v) => {
        it.amount = v ?? 0;
        if (state.recomputed?.item === it) state.recomputed = null;
        recheck();
      }, { "aria-label": "Thành tiền" })),
      h("td", { class: "del" }, h("button", { class: "icon", disabled: only, "aria-label": `Xóa dòng ${it.name}`, onclick: () => deleteLine(i) }, "×")),
    )),
    h("tr", {}, h("td", { colspan: "4" }, h("button", { class: "link", id: "add-line", onclick: addLine }, "+ Thêm dòng"))),
  );
  // No subtotal read: say so, since an empty box looks like a fault (phone test, 16 Dec).
  const noSubtotal = h("span", { class: "vatinc" }, "không thấy trên ảnh, nhập nếu có in");
  show(noSubtotal, r.subtotal == null);
  const row = (field, cls = "") => h("tr", { class: cls, "data-field": field },
    h("td", { class: "label", colspan: "2" }, FIELD_LABELS[field],
      field === "vat" ? h("label", { class: "vatinc" },
        h("input", { type: "checkbox", checked: !!r.vat_included, onchange: (e) => { r.vat_included = e.target.checked; recheck(); } }),
        "đã gồm trong giá") : null,
      field === "subtotal" ? noSubtotal : null),
    h("td", { class: "amt" }, moneyInput(r[field], (v) => {
      r[field] = field === "subtotal" ? v : (v ?? 0);
      if (field === "subtotal") show(noSubtotal, v == null);
      recheck();
    }, { "aria-label": FIELD_LABELS[field], placeholder: field === "subtotal" ? "—" : null })),
    h("td", {}),
  );
  const attachRow = () => {
    let pick = -1, amount = r.discount;
    const amt = moneyInput(amount, (v) => { amount = v; }, { "aria-label": "Số tiền giảm của riêng món" });
    return h("tr", { class: "attach" }, h("td", { colspan: "4" }, h("div", { class: "money-row" },
      h("select", { "aria-label": "Giảm giá này của riêng món nào?", onchange: (e) => {
        pick = Number(e.target.value);
        if (pick >= 0) { amount = Math.min(r.discount, r.items[pick].amount); amt.value = nf.format(amount); }
      } },
        h("option", { value: "-1" }, "Của riêng món…"),
        r.items.map((it, i) => h("option", { value: String(i) }, it.name))),
      amt,
      h("button", { class: "secondary small", onclick: () => { if (pick >= 0 && amount > 0) moveDiscount(pick, amount, false); } }, "Gắn"))));
  };
  $("totals").replaceChildren(...[row("subtotal", "sep"), row("discount"), r.discount > 0 ? attachRow() : null,
    row("service_fee"), row("vat"), row("total", "sep")].filter(Boolean));
  const u = state.undo;
  show($("undo"), !!u);
  if (u) $("undo").replaceChildren(h("span", {}, `Đã xóa “${u.item.name}” ${vnd(u.item.amount)}`), h("button", { class: "link", onclick: undoDelete }, "Hoàn tác"));
  renderCheck();
}

async function recheck() {
  if (state.job?.kind === "split") dropPlan(); // the sentence is being read for the receipt before this edit
  dropSplit();
  state.accepted = false;
  if (state.plan) renderPlan(); // same lines, maybe other names and amounts
  const seq = ++recheckSeq;
  try {
    const c = await postJSON("/api/check", state.receipt);
    if (seq !== recheckSeq) return;
    state.check = c;
  } catch (e) {
    if (seq === recheckSeq) showError($("check-banner"), e.message);
    return;
  }
  renderCheck();
}

// ---------------------------------------------------------------- step 3: sentence
function renderChips() {
  const group = people();
  const examples = group.length > 1 ? [`${group.join(", ")} chia đều`]
    : ["Phước, Khôi, Nam chia đều", "Phước, Khôi, Nam, Linh chia đều, Nam bao"];
  $("chips").replaceChildren(...examples.map((t) => h("button", { class: "chip", onclick: () => { $("sentence").value = t; dropPlan(); } }, t)));
}

$("sentence").addEventListener("input", dropPlan);
$("split-btn").addEventListener("click", () => parseSentence(state.accepted));

function message(box, ...nodes) { say(box, "err", ...nodes); }

// a question that needs a choice is a caution (amber), not an error (red)
function say(box, kind, ...nodes) {
  box.replaceChildren(h("div", { class: `banner ${kind}` }, nodes));
  show(box, true);
  goTo(box, "center");
}

function askMismatch(box, c, goOn) {
  state.check = c;
  renderCheck();
  say(box, "warn",
    h("b", {}, `Hóa đơn còn lệch (${mismatchText(c)}). `),
    `Sửa trước, hay chia luôn theo tổng ${vnd(state.receipt.total)}?`,
    h("div", { class: "row", style: "margin-top:10px" },
      h("button", { onclick: () => { show(box, false); goTo($("step-receipt")); } }, "Sửa trước"),
      h("button", { class: "secondary", onclick: () => { state.accepted = true; goOn(); } }, "Chia luôn")));
}

async function parseSentence(accepted) {
  const sentence = $("sentence").value.trim();
  const box = $("sentence-msg");
  dropPlan();
  state.accepted = accepted;
  if (!sentence) { message(box, "Viết một câu: ai đi ăn, ai ăn món nào, ai bao.", chooseByHand()); return; }
  await waitForSentence(null, accepted);
}

const chooseByHand = () => h("div", { class: "row", style: "margin-top:10px" },
  h("button", { class: "secondary", onclick: () => openPlan({ people: people(), assignments: [], default_people: null, treats: [] }, null) }, "Tự chọn người và món"));

// job: one to pick up again after a reload, or null to send the sentence.
async function waitForSentence(job, accepted) {
  const box = $("sentence-msg");
  const seq = parseSeq;
  const current = () => seq === parseSeq;
  const btn = $("split-btn");
  busy(btn, true, "Đang đọc câu…");
  try {
    // The server checks the receipt again and answers 409 when it does not add up, so an edit made
    // just before this tap cannot slip through.
    job ??= await sendJob("/api/jobs/split", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ receipt: state.receipt, sentence: $("sentence").value.trim(), accept_mismatch: accepted }) });
    if (!current()) return;
    state.job = { kind: "split", id: job.id };
    saveBill();
    const r = await followJob(job, current, (s, ok) => { btn.textContent = waitText("split", "Đang đọc câu", "thường dưới 20 giây")(s, ok); });
    if (!r) return;
    state.job = null;
    openPlan(r.instruction, r);
  } catch (e) {
    if (!current()) return;
    state.job = null;
    saveBill();
    if (e.gone) {
      message(box, GONE, h("div", { class: "row", style: "margin-top:10px" },
        h("button", { onclick: () => parseSentence(accepted) }, "Gửi lại câu")));
    } else if (e.status === 409) askMismatch(box, e.body.check, () => parseSentence(true));
    else message(box, e.message, chooseByHand());
  } finally { busy(btn, false); }
}

// ---------------------------------------------------------------- step 4: who shares what
// No amounts here: the user first checks, and corrects, what the parser understood.
// expanded line; names the user said are one person; the plan before the last change (undo), what it was
const planUi = { open: null, confirmed: new Set(), before: null, undo: null, said: "" };

function openPlan(instruction, parse) {
  state.plan = structuredClone(instruction);
  state.parse = parse;
  if (parse) techLine("split", engineLine("Hiểu câu bởi", parse));
  if (parse && parse.fallback === undefined) parse.fallback = fellBack("split", parse); // kept in the draft with the parse
  $("parse-fallback").textContent = parse?.fallback ? PARSE_FALLBACK : "";
  show($("parse-fallback"), !!parse?.fallback);
  planUi.open = null;
  planUi.confirmed.clear();
  planUi.undo = null;
  show($("plan-undo"), false);
  show($("sentence-msg"), false);
  renderPlan();
  show($("step-plan"), true);
  saveBill();
  goTo($("step-plan"));
}

const assignmentOf = (i) => state.plan.assignments.find((a) => a.item === i);
const restPeople = () => state.plan.default_people ?? state.plan.people;

function setAssignment(i, a) {
  const others = state.plan.assignments.filter((x) => x.item !== i);
  state.plan.assignments = (a ? [...others, { item: i, ...a }] : others).sort((x, y) => x.item - y.item);
}

function setRest(names) {
  const all = state.plan.people.every((p) => names.includes(p));
  state.plan.default_people = all || !names.length ? null : names;
}

// Counts said or typed for a line: part of its quantity when they fit in it (the rest is shared by
// the "other lines" group), relative shares when they add up to as much or more.
function setCounts(i, pairs) {
  const used = pairs.filter(([, n]) => n > 0);
  if (!used.length) return setAssignment(i, null);
  const names = used.map(([p]) => p);
  const counts = used.map(([, n]) => n);
  const sum = counts.reduce((a, b) => a + b, 0);
  return setAssignment(i, { people: names, [sum < state.receipt.items[i].quantity ? "units" : "weights"]: counts });
}

const countsLeft = (a) => (a.units ? state.receipt.items[a.item].quantity - a.units.reduce((x, y) => x + y, 0) : 0);

function ownersText(i) {
  const a = assignmentOf(i);
  if (!a) return restPeople().length === state.plan.people.length ? "mọi người" : restPeople().join(", ");
  const n = a.units || a.weights;
  let text = n ? a.people.map((p, k) => `${p} ${nf.format(n[k])}`).join(", ") + (a.weights ? " (tỉ lệ)" : "") : a.people.join(", ");
  const left = countsLeft(a);
  if (left > 1e-9) text += `; còn ${nf.format(left)}: ${restPeople().join(", ")}`;
  return text;
}

function treatText(t) {
  return `${t.payer} bao ${t.covers ? t.covers.join(", ") : "cả bàn"}` + (t.items ? ` (${t.items.map((i) => state.receipt.items[i].name).join(", ")})` : "");
}

function planChanged() {
  const key = document.activeElement?.dataset?.key;
  planUi.undo = { plan: planUi.before, open: planUi.open, key };
  dropSplit();
  renderPlan();
  showUndo(planUi.said || "Đã sửa.");
  planUi.said = "";
  refocus(key);
}

// After a redraw the same control (data-key) gets focus back, or, if it is gone, the line or group it was in.
function refocus(key) {
  if (!key) return;
  const sel = (k) => document.querySelector(`#plan [data-key="${CSS.escape(k)}"]`);
  const el = sel(key) || sel(key.split("|")[0]) || $("plan-undo").querySelector("button");
  el?.focus({ preventScroll: true });
}

function showUndo(text, undo = true) {
  const bar = $("plan-undo");
  bar.replaceChildren(h("span", {}, text), undo ? h("button", { class: "link", onclick: undoPlan }, "Hoàn tác") : "");
  show(bar, true);
}

function undoPlan() {
  const u = planUi.undo;
  if (!u?.plan) return;
  state.plan = u.plan;
  planUi.open = u.open;
  planUi.undo = null;
  dropSplit();
  renderPlan();
  $("plan-undo").replaceChildren(h("span", {}, "Đã hoàn tác."));
  refocus(u.key);
}

function addPerson(name) {
  const n = cleanName(name);
  if (!n || state.plan.people.includes(n)) return;
  state.plan.people.push(n);
  planUi.confirmed.add(n); // typed by the user: no need to ask if it is one person
  planUi.said = `Thêm ${n}.`;
  planChanged();
}

// Put names in place of one person everywhere ([] removes the person).
function replacePerson(old, names) {
  const plan = state.plan;
  const swap = (list) => [...new Set(list.flatMap((p) => (p === old ? names : [p])))];
  plan.people = swap(plan.people);
  plan.assignments = plan.assignments.flatMap((a) => {
    const k = a.people.indexOf(old);
    if (k < 0) return [a];
    const n = a.units || a.weights;
    if (n && !names.length) { // the others keep their counts
      const drop = (l) => l && l.filter((_, x) => x !== k);
      return a.people.length > 1 ? [{ ...a, people: drop(a.people), units: drop(a.units), weights: drop(a.weights) }] : [];
    }
    const owners = swap(a.people);
    return owners.length ? [{ item: a.item, people: owners }] : [];
  });
  if (plan.default_people) setRest(swap(plan.default_people));
  plan.treats = plan.treats.flatMap((t) => {
    const payer = t.payer === old ? names.at(-1) : t.payer;
    const covers = t.covers && swap(t.covers);
    return payer && (!covers || covers.length) ? [{ ...t, payer, covers }] : [];
  });
  planChanged();
}

function planQuestions() {
  const plan = state.plan;
  const ask = (text, ...buttons) => h("div", { class: "ask" }, text, h("div", { class: "row" }, buttons));
  const link = (label, onclick) => h("button", { class: "link", onclick }, label);
  const out = [];
  const inLedger = new Set(ledger.bills.flatMap((b) => b.instruction.people));
  for (const p of plan.people) {
    const words = p.split(" ");
    if (words.length > 1 && !planUi.confirmed.has(p) && !inLedger.has(p)) {
      out.push(ask(`“${p}” là một người hay ${words.length} người?`,
        link("Một người", () => { planUi.confirmed.add(p); renderPlan(); }),
        link(`Tách: ${words.join(", ")}`, () => replacePerson(p, words))));
    }
  }
  const known = new Set(plan.people.flatMap((p) => fold(p).split(" ")));
  for (const n of state.parse?.names.missing ?? []) {
    if (!fold(n).split(" ").every((w) => known.has(w)) && !planUi.confirmed.has(n)) {
      out.push(ask(`“${n}” có trong câu nhưng chưa có trong danh sách người.`,
        link(`Thêm ${n}`, () => addPerson(n)), link("Không phải tên người", () => { planUi.confirmed.add(n); renderPlan(); })));
    }
  }
  for (const n of state.parse?.names.invented ?? []) {
    if (plan.people.includes(n) && !planUi.confirmed.has(n)) {
      out.push(ask(`“${n}” không có trong câu.`, link(`Bỏ ${n}`, () => replacePerson(n, [])),
        link("Giữ lại", () => { planUi.confirmed.add(n); renderPlan(); })));
    }
  }
  // "Tiger chia đều cho A, B": the laptop matched the words to one line of the bill. Ask about that line,
  // as long as it is still there under the same name.
  for (const g of state.parse?.names.items ?? []) {
    const it = state.receipt.items[g.item];
    const key = `item:${g.item}`;
    if (!it || it.name !== g.name || !g.people.every((p) => plan.people.includes(p)) || planUi.confirmed.has(key)) continue;
    const a = assignmentOf(g.item);
    const now = a ? a.people : restPeople();
    if (!a?.units && !a?.weights && now.length === g.people.length && g.people.every((p) => now.includes(p))) continue;
    out.push(ask(`Câu ghi “${g.said}” chia cho ${g.people.join(", ")}, nhưng ${it.name} đang chia cho ${ownersText(g.item)}.`,
      link(`Chia ${it.name} cho ${g.people.join(", ")}`, () => { setAssignment(g.item, { people: g.people }); planChanged(); }),
      link("Giữ như hiện tại", () => { planUi.confirmed.add(key); renderPlan(); })));
  }
  const listed = (state.parse?.names.shared ?? []).filter((p) => plan.people.includes(p));
  const same = (group) => group.length === listed.length && listed.every((p) => group.includes(p));
  const restUsed = state.receipt.items.some((_, i) => { const a = assignmentOf(i); return !a || countsLeft(a) > 1e-9; });
  const asked = listed.length > 1 && !planUi.confirmed.has("shared") && !same(restPeople()) && (restUsed || !state.parse.names.shared_rest) && !plan.assignments.some((a) => !state.parse.names.shared_rest && same(a.people));
  if (asked) {
    const keep = link(state.parse.names.shared_rest ? "Giữ như hiện tại" : "Đã kiểm tra", () => { planUi.confirmed.add("shared"); renderPlan(); });
    out.push(state.parse.names.shared_rest
      ? ask(`Câu ghi chia đều ${listed.join(", ")}, nhưng các món còn lại đang chia cho ${restPeople().join(", ")}.`,
        link(`Chia cho ${listed.join(", ")}`, () => { setRest(listed); planChanged(); }), keep)
      : ask(`Câu ghi chia đều ${listed.join(", ")}, nhưng chưa món nào chia đúng cho nhóm này. Hãy xem lại từng món.`, keep));
  }
  const idle = plan.people.filter((p) => !plan.assignments.some((a) => a.people.includes(p)) && !(restUsed && restPeople().includes(p)));
  if (idle.length && !(asked && idle.every((p) => listed.includes(p)))) { // one question for one cause
    const some = plan.people.filter((p) => restPeople().includes(p) || idle.includes(p));
    const choices = some.length < plan.people.length ? [plan.people, some] : [some];
    out.push(ask(`${idle.join(", ")} chưa chia món nào.` + (restUsed ? " Các món còn lại chia cho:" : ""),
      ...(restUsed ? choices.map((c) => link(c === plan.people ? "Mọi người" : c.join(", "), () => { setRest(c); planChanged(); })) : [])));
  }
  return out;
}

const toggle = (list, p) => state.plan.people.filter((x) => (x === p ? !list.includes(p) : list.includes(x)));

function whoButtons(selected, onpick, scope, label, onempty) {
  return h("div", { class: "who", role: "group", "aria-label": label }, state.plan.people.map((p) => h("button", {
    "aria-pressed": String(selected.includes(p)), "data-key": `${scope}|${p}`,
    onclick: () => {
      const on = !selected.includes(p), next = toggle(selected, p);
      if (next.length) { onpick(next); planUi.said = `${on ? "Thêm" : "Bỏ"} ${p} ${on ? "vào" : "khỏi"} ${label.replace(/^Ai ăn /, "")}.`; }
      else if (onempty) { onempty(); planUi.said = `Bỏ ${p}: ${label.replace(/^Ai ăn /, "")} về món chung.`; }
      else { showUndo("Món chung cần ít nhất một người.", false); return; }
      planChanged();
    },
  }, p)));
}

const chevron = () => {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16"); svg.setAttribute("class", "chev"); svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = '<path d="M3.5 6l4.5 4.5L12.5 6" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>';
  return svg;
};

function planLine(it, i) {
  const a = assignmentOf(i);
  const counts = a && (a.units || a.weights);
  const owners = h("span", { class: "owners" + (a ? "" : " rest") }, ownersText(i));
  // Named dishes went to people and this one was never mentioned: sharing it is our convention, not the user's words.
  const silent = !a && state.parse && state.plan.assignments.length > 0 && !state.parse.names.rest_said;
  const rest = restPeople();
  const note = silent ? h("span", { class: "unsaid" }, "Không nhắc tới, đang "
    + (rest.length === 1 ? `tính cho ${rest[0]}` : `chia đều cho ${rest.length === state.plan.people.length ? "cả nhóm" : rest.join(", ")}`)) : null;
  const el = h("details", { class: "plan-line", open: planUi.open === i, ontoggle: () => {
    if (el.open) planUi.open = i; else if (planUi.open === i) planUi.open = null;
  } }, h("summary", { "data-key": `line:${i}` },
    h("span", { class: "dish" }, it.name + (it.quantity === 1 ? "" : ` × ${nf.format(it.quantity)}`), note || owners),
    h("span", { class: "end" }, h("span", { class: "num" }, vnd(it.amount)), chevron())));
  if (counts) {
    const now = new Map(a.people.map((p, k) => [p, counts[k]]));
    el.append(h("div", { class: "counts" }, state.plan.people.flatMap((p) => [h("span", {}, p), h("input", {
      inputmode: "decimal", "aria-label": `Số phần của ${p}`, "data-key": `count:${i}|${p}`, value: now.has(p) ? String(now.get(p)).replace(".", ",") : "",
      onfocus: (e) => e.target.select(),
      onchange: (e) => { // keep the fields, so the keyboard stays open for the next person
        const n = Number(e.target.value.replace(",", "."));
        now.set(p, n > 0 && Number.isFinite(n) ? n : 0);
        e.target.value = now.get(p) ? String(now.get(p)).replace(".", ",") : "";
        planUi.undo = { plan: planUi.before, open: planUi.open, key: e.target.dataset.key };
        setCounts(i, state.plan.people.map((x) => [x, now.get(x) ?? 0]));
        planUi.before = structuredClone(state.plan);
        showUndo(`Đổi số phần của ${p} ở ${it.name}.`);
        owners.textContent = ownersText(i);
        dropSplit();
        renderPlanQuestions();
      } })])));
  } else {
    el.append(whoButtons(a ? a.people : restPeople(), (next) => setAssignment(i, { people: next }), `line:${i}`,
      `Ai ăn ${it.name}`, a ? () => setAssignment(i, null) : null));
  }
  const change = (label, fn) => h("button", { class: "link", onclick: () => { fn(); planChanged(); } }, label);
  el.append(h("div", { class: "row" },
    counts ? change("Chia đều", () => setAssignment(i, { people: a.people }))
      : change("Chia theo số phần", () => { const who = a ? a.people : restPeople(); setAssignment(i, { people: who, weights: who.map(() => 1) }); }),
    a ? change("Như các món còn lại", () => setAssignment(i, null)) : null));
  return el;
}

function renderPlanQuestions() {
  $("plan-questions").replaceChildren(...planQuestions());
}

function renderPlan() {
  const plan = state.plan;
  // A smaller quantity on the receipt can leave more units than the line has.
  plan.assignments.filter((a) => countsLeft(a) < 0).forEach((a) => setAssignment(a.item, { people: a.people, weights: a.units }));
  const name = h("input", { class: "wide", placeholder: "Thêm người", "aria-label": "Thêm người", maxlength: "60", "data-key": "add-person",
    onkeydown: (e) => { if (e.key === "Enter") addPerson(name.value); } });
  const full = plan.treats.find((t) => !t.covers && !t.items);
  $("plan").replaceChildren(...[
    // one notice, not two: after a backup parse, the line on "Ai ăn gì?" stands for this one
    state.parse?.by_rules && !state.parse.fallback ? h("div", { class: "banner warn" }, "Câu này app chưa chắc, xem lại từng món giúp.") : null,
    h("div", { id: "plan-questions" }),
    h("div", { class: "meta" }, "Ai đi ăn"),
    h("div", { class: "tags", role: "group", "aria-label": "Ai đi ăn" }, plan.people.map((p) => h("span", { class: "tag" }, p,
      h("button", { class: "icon", "aria-label": `Bỏ ${p}`, "data-key": "people", disabled: plan.people.length < 2,
        onclick: () => { planUi.said = `Bỏ ${p}.`; replacePerson(p, []); } }, "×")))),
    h("div", { class: "money-row" }, name, h("button", { class: "secondary small", onclick: () => addPerson(name.value) }, "Thêm")),
    ...(plan.people.length ? [
      h("div", { class: "meta" }, "Món chung chia cho"),
      whoButtons(restPeople(), setRest, "rest", "Món chung chia cho"),
      h("div", { class: "meta", style: "margin-bottom:6px" }, "Từng món"),
      ...state.receipt.items.map(planLine),
      h("div", { class: "plan-line", style: "padding-top:10px" },
        plan.treats.map((t, k) => h("div", { class: "undo" }, h("span", {}, treatText(t)),
          h("button", { class: "icon", "aria-label": `Bỏ: ${treatText(t)}`, onclick: () => { plan.treats.splice(k, 1); planChanged(); } }, "×"))),
        full ? null : h("select", { "aria-label": "Ai bao cả bàn", onchange: (e) => {
          if (e.target.value) { plan.treats.push({ payer: e.target.value, covers: null, items: null }); planChanged(); }
        } }, h("option", { value: "" }, "Có ai bao cả bàn không?"), plan.people.map((p) => h("option", { value: p }, p)))),
    ] : []),
  ].filter(Boolean));
  renderPlanQuestions();
  $("calc-btn").disabled = !plan.people.length;
  planUi.before = structuredClone(plan); // what "Hoàn tác" goes back to after the next change
}

$("calc-btn").addEventListener("click", calculate);

async function calculate() {
  dropSplit();
  const seq = calcSeq;
  const btn = $("calc-btn");
  busy(btn, true, "Đang tính…");
  try {
    const r = await postJSON("/api/split", { receipt: state.receipt, instruction: state.plan, accept_mismatch: state.accepted });
    if (seq !== calcSeq) return;
    state.split = r;
    renderResult(r);
    show($("step-result"), true);
    goTo($("step-result"));
  } catch (e) {
    if (seq !== calcSeq) return;
    if (e.status === 409) askMismatch($("calc-msg"), e.body.check, calculate);
    else message($("calc-msg"), e.message);
  } finally { busy(btn, false); }
}

// ---------------------------------------------------------------- step 5: amounts
function renderResult(r) {
  const res = r.result;
  const shares = res.shares.map((s) => h("details", { class: "person" },
    h("summary", {}, h("span", {}, s.person), h("span", { class: "amount" }, vnd(s.amount))),
    h("div", { class: "breakdown" },
      h("span", {}, "Phần món"), h("span", {}, vnd(s.items)),
      s.discount ? [h("span", {}, "Giảm giá"), h("span", {}, "−" + vnd(s.discount))] : null,
      s.service_fee ? [h("span", {}, "Phí phục vụ"), h("span", {}, vnd(s.service_fee))] : null,
      s.vat ? [h("span", {}, "VAT"), h("span", {}, vnd(s.vat))] : null,
      h("span", {}, "Chính xác"), h("span", {}, vnd2(s.exact)),
    ),
  ));
  const diff = res.rounding_diff;
  $("result").replaceChildren(...[
    r.check.ok ? null : h("div", { class: "banner warn" }, `Hóa đơn còn lệch (${mismatchText(r.check)}). Đang chia theo tổng in trên hóa đơn, nên số tiền có thể sai.`),
    ...shares,
    r.instruction.treats.length ? h("div", { class: "meta" }, r.instruction.treats.map(treatText).join("; ")) : null,
    h("div", { class: "meta" }, `Tổng hóa đơn ${vnd(res.total)}` + (diff ? ` · làm tròn ${diff > 0 ? "+" : "−"}${vnd(Math.abs(diff))}` : "")),
    state.parse ? null : h("div", { class: "meta" }, "Người và món chọn bằng tay"),
  ].filter(Boolean));
  $("save-bill").textContent = state.editing ? "Cập nhật bill trong sổ" : "Lưu vào sổ";
  renderPay();
}

// ---------------------------------------------------------------- VietQR: pay back the person who paid
// Bank accounts are kept on this device only, by name, like the ledger, and survive "Xóa cả sổ".
// The laptop builds each code (aitra.vietqr, aitra.qr) and keeps nothing; no outside service is used.
const ACCOUNTS = "aitra-accounts-v1";
let accounts = {};
let banks = []; // [{bin, name}] from the laptop's static list
function loadAccounts() {
  try {
    const a = JSON.parse(localStorage.getItem(ACCOUNTS));
    if (a && typeof a === "object" && !Array.isArray(a)) accounts = a;
  } catch { /* none */ }
}
function storeAccounts() {
  try { localStorage.setItem(ACCOUNTS, JSON.stringify(accounts)); } catch { /* private mode: keep in memory */ }
}
const accountKey = (name) => finalName(cleanName(name));
const accountOf = (name) => accounts[accountKey(name)];
const bankName = (bin) => banks.find((b) => b.bin === bin)?.name ?? `BIN ${bin}`;
const masked = (acc) => "••••" + acc.slice(-4);
function accountsChanged() {
  storeAccounts();
  renderPay();
  if (ledgerResult?.ok) renderLedgerResult();
}

function accountForm(name) {
  const cur = accountOf(name) || {};
  let bin = cur.bin || "";
  let other = !!bin && !banks.some((b) => b.bin === bin);
  const binInput = h("input", { value: other ? bin : "", inputmode: "numeric", maxlength: "6", placeholder: "Mã BIN, 6 số",
    "aria-label": "Mã BIN của ngân hàng", class: other ? "" : "hidden" });
  const acc = h("input", { value: cur.account || "", inputmode: "numeric", autocomplete: "off", maxlength: "24",
    placeholder: "Số tài khoản", "aria-label": `Số tài khoản của ${name}` });
  const msg = h("div", { class: "meta", role: "status" });
  const save = async (e) => {
    const b = other ? binInput.value.trim() : bin;
    const a = acc.value.replace(/[\s.-]/g, "");
    if (!b) { msg.textContent = "Chọn ngân hàng."; return; }
    e.target.disabled = true;
    try {
      await postJSON("/api/vietqr", { bin: b, account: a }); // the laptop checks the fields
    } catch (err) { msg.textContent = err.message; e.target.disabled = false; return; }
    accounts[accountKey(name)] = { bin: b, account: a };
    accountsChanged();
  };
  return h("div", { class: "account" },
    h("div", { class: "meta" }, `Tài khoản nhận tiền của ${name}. Chỉ lưu trên điện thoại này.`),
    h("div", { class: "money-row" },
      h("select", { "aria-label": "Ngân hàng", onchange: (e) => {
        other = e.target.value === "other";
        bin = other ? "" : e.target.value;
        binInput.classList.toggle("hidden", !other);
      } },
        h("option", { value: "", selected: !bin }, "Ngân hàng…"),
        banks.map((b) => h("option", { value: b.bin, selected: !other && b.bin === bin }, b.name)),
        h("option", { value: "other", selected: other }, "Ngân hàng khác (nhập BIN)")),
      binInput),
    h("div", { class: "money-row" }, acc, h("button", { class: "small", onclick: save }, "Lưu")),
    cur.bin ? h("button", { class: "link", onclick: () => { delete accounts[accountKey(name)]; accountsChanged(); } }, "Xóa tài khoản này") : null,
    msg);
}

// A button that shows or hides the QR code for one transfer, and the box it fills.
function qrToggle(from, to, amount, note) {
  const box = h("div", { class: "qr hidden" });
  const btn = h("button", { class: "secondary small", "aria-label": `Mã QR để ${from} chuyển cho ${to}`, onclick: async () => {
    if (!box.classList.contains("hidden")) { show(box, false); return; }
    const a = accountOf(to);
    show(box, true);
    box.replaceChildren(h("div", { class: "meta" }, "Đang tạo mã…"));
    try {
      const r = await postJSON("/api/vietqr", { bin: a.bin, account: a.account, amount, note });
      box.replaceChildren(
        h("img", { src: "data:image/svg+xml;charset=utf-8," + encodeURIComponent(r.svg), alt: `Mã VietQR: ${from} chuyển ${vnd(amount)} cho ${to}` }),
        h("div", { class: "meta" }, `${from} quét bằng app ngân hàng: ${vnd(amount)} cho ${to}, ${bankName(a.bin)} ${masked(a.account)}. `
          + "Xem lại tên người nhận và số tiền trong app trước khi chuyển."));
    } catch (e) { box.replaceChildren(h("div", { class: "meta" }, e.message)); }
  } }, "QR");
  return [btn, box];
}

// Under the amounts: who paid the restaurant, and a code for each person who owes them.
function renderPay() {
  const r = state.split;
  if (!r) { $("pay").replaceChildren(); return; }
  const names = r.instruction.people;
  if (!names.includes(state.payTo)) {
    const saved = names.filter((n) => accountOf(n));
    state.payTo = saved.length === 1 ? saved[0] : "";
  }
  const to = state.payTo;
  const a = to && accountOf(to);
  const label = state.receipt?.merchant || "AiTra";
  const owe = to ? r.result.shares.filter((s) => s.person !== to && s.amount > 0) : [];
  $("pay").replaceChildren(...[
    h("h3", {}, "Trả lại bằng VietQR"),
    h("div", { class: "money-row" },
      h("select", { "aria-label": "Ai đã trả cho quán?", onchange: (e) => { state.payTo = e.target.value; renderPay(); } },
        h("option", { value: "", selected: !to }, "Ai đã trả cho quán?"),
        names.map((n) => h("option", { value: n, selected: n === to }, n)))),
    to && !a ? accountForm(to) : null,
    a ? h("div", { class: "meta" }, `Nhận vào ${bankName(a.bin)} ${masked(a.account)} `,
      h("button", { class: "link", onclick: (e) => e.target.parentElement.after(accountForm(to)) }, "Sửa")) : null,
    ...(a ? owe.map((s) => {
      const [btn, box] = qrToggle(s.person, to, s.amount, `${s.person} trả ${to} ${label}`);
      const paid = handoff.split === r && handoff.to === to && handoff.paid.has(s.person);
      return [h("div", { class: "pay-row" }, h("span", {}, h("b", {}, s.person), " · ", vnd(s.amount), paid ? h("span", { class: "paid" }, " · Đã trả") : ""), btn), box];
    }) : []),
    a && owe.length ? h("button", { id: "handoff-open", style: "width:100%;margin-top:10px", onclick: () => openHandoff(owe, to, label) }, "Đưa máy cho từng người quét") : null,
    a && !owe.length ? h("div", { class: "meta" }, "Không ai cần trả lại.") : null,
  ].flat().filter(Boolean));
}

// ---------------------------------------------------------------- hand the phone round
// One person per screen: name, amount, the code to scan; "Đã trả" is kept on this phone for this bill.
// People who pay nothing (treated, or 0) are not in the list. Android's back button closes it.
const handoff = { list: [], i: 0, to: "", split: null, paid: new Set(), qr: new Map() };

function openHandoff(owe, to, label) {
  if (handoff.split !== state.split || handoff.to !== to) handoff.paid.clear();
  Object.assign(handoff, { split: state.split, to, list: owe.map((s) => ({ person: s.person, amount: s.amount, note: `${s.person} trả ${to} ${label}` })) });
  const next = handoff.list.findIndex((p) => !handoff.paid.has(p.person));
  handoff.i = next < 0 ? 0 : next;
  show($("handoff"), true);
  document.querySelector("main").inert = true;
  document.documentElement.classList.add("noscroll");
  history.pushState({ handoff: true }, "");
  renderHandoff();
  $("handoff-name").focus();
}

function closeHandoff(fromHistory = false) {
  if ($("handoff").classList.contains("hidden")) return;
  show($("handoff"), false);
  document.querySelector("main").inert = false;
  document.documentElement.classList.remove("noscroll");
  if (!fromHistory && history.state?.handoff) history.back();
  renderPay(); // the "Đã trả" marks in the list
  $("handoff-open")?.focus({ preventScroll: true });
}

async function renderHandoff() {
  const { list, i, to } = handoff;
  const p = list[i], a = accountOf(to);
  const paid = handoff.paid.has(p.person);
  $("handoff-count").textContent = `${i + 1}/${list.length}`;
  $("handoff-name").textContent = p.person;
  $("handoff-to").textContent = `chuyển cho ${to}`;
  $("handoff-amount").textContent = vnd(p.amount);
  $("handoff-bank").textContent = a ? `${bankName(a.bin)} ${masked(a.account)}. Xem lại tên người nhận và số tiền trong app ngân hàng trước khi chuyển.` : "";
  $("handoff-paid").setAttribute("aria-pressed", String(paid));
  $("handoff-paid").textContent = paid ? "Đã trả" : "Đánh dấu đã trả";
  $("handoff-prev").disabled = i === 0;
  $("handoff-next").textContent = i === list.length - 1 ? "Xong" : "Người tiếp theo";
  const box = $("handoff-qr");
  if (!a) { box.replaceChildren(); return; }
  const key = [p.person, p.amount, to, a.bin, a.account].join("|");
  let svg = handoff.qr.get(key);
  if (!svg) {
    box.replaceChildren(h("div", { class: "meta" }, "Đang tạo mã…"));
    try {
      svg = (await postJSON("/api/vietqr", { bin: a.bin, account: a.account, amount: p.amount, note: p.note })).svg;
      handoff.qr.set(key, svg);
    } catch (e) {
      if (handoff.list[handoff.i] === p) box.replaceChildren(h("div", { class: "meta" }, e.message));
      return;
    }
    if (handoff.list[handoff.i] !== p) return; // moved on while the code was made
  }
  box.replaceChildren(h("img", { src: "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg),
    alt: `Mã VietQR: ${p.person} chuyển ${vnd(p.amount)} cho ${to}` }));
}

function moveHandoff(step) {
  const j = handoff.i + step;
  if (j < 0) return;
  if (j >= handoff.list.length) { closeHandoff(); return; }
  handoff.i = j;
  renderHandoff();
}

$("handoff-close").addEventListener("click", () => closeHandoff());
$("handoff-prev").addEventListener("click", () => moveHandoff(-1));
$("handoff-next").addEventListener("click", () => moveHandoff(1));
$("handoff-paid").addEventListener("click", () => {
  const p = handoff.list[handoff.i].person;
  if (handoff.paid.has(p)) handoff.paid.delete(p); else handoff.paid.add(p);
  renderHandoff();
});
window.addEventListener("popstate", () => closeHandoff(true));
$("handoff").addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeHandoff();
  else if (e.key === "ArrowRight" && e.target.tagName !== "INPUT") moveHandoff(1);
  else if (e.key === "ArrowLeft" && e.target.tagName !== "INPUT") moveHandoff(-1);
});
{ // swipe left for the next person, right for the one before
  let x0 = null, y0 = 0;
  $("handoff-card").addEventListener("touchstart", (e) => { x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; }, { passive: true });
  $("handoff-card").addEventListener("touchend", (e) => {
    if (x0 == null) return;
    const dx = e.changedTouches[0].clientX - x0, dy = e.changedTouches[0].clientY - y0;
    x0 = null;
    if (Math.abs(dx) > 60 && Math.abs(dx) > 1.5 * Math.abs(dy)) moveHandoff(dx < 0 ? 1 : -1);
  });
}

// ---------------------------------------------------------------- ledger of several bills
// Kept on this device only (localStorage), so a reload, or the phone closing the tab while the
// camera is open, loses nothing. The server is stateless and gets the whole ledger each time.
// bills: {id, label, receipt, sentence, instruction, checkOk, payments: [{person, amount}]}
const STORE = "aitra-ledger-v1";
const emptyLedger = () => ({ bills: [], transfers: [], merges: {}, extra: [] });
let ledger = emptyLedger();
let ledgerResult = null; // the answer for the ledger as it is now, or null while it is being computed
let ledgerSeq = 0;

function loadLedger() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE));
    if (saved && Array.isArray(saved.bills)) ledger = { ...emptyLedger(), ...saved };
  } catch { /* no storage, or damaged data: start empty */ }
}
function storeLedger() {
  try { localStorage.setItem(STORE, JSON.stringify(ledger)); } catch { /* private mode: keep in memory */ }
}

const cleanName = (n) => n.normalize("NFC").trim().split(/\s+/).join(" ");
const fold = (n) => n.normalize("NFD").replace(/\p{M}/gu, "").replace(/đ/gi, "d").toLowerCase();
function finalName(n) {
  for (let i = 0; Object.hasOwn(ledger.merges, n) && i < 100; i++) n = ledger.merges[n];
  return n;
}
function people() {
  const names = [
    ...ledger.bills.flatMap((b) => [...b.instruction.people, ...b.payments.map((p) => p.person)]),
    ...ledger.transfers.flatMap((t) => [t.sender, t.receiver]),
    ...ledger.extra,
  ];
  return [...new Set(names.filter(Boolean).map((n) => finalName(cleanName(n))))];
}

// Rows still being filled in are not sent.
const paymentDone = (p) => p.person && p.amount > 0;
const PAYMENT_TOLERANCE = 500; // aitra.ledger
const transferDone = (t) => t.sender && t.receiver && t.amount > 0 && finalName(t.sender) !== finalName(t.receiver);

$("save-bill").addEventListener("click", () => {
  const s = state.split;
  if (!s) return;
  const data = { receipt: structuredClone(state.receipt), sentence: $("sentence").value.trim(), instruction: s.instruction, checkOk: s.check.ok };
  const old = ledger.bills.find((b) => b.id === state.editing);
  if (old) Object.assign(old, data);
  else {
    ledger.bills.push({
      id: Date.now(), label: state.receipt.merchant || `Bill ${ledger.bills.length + 1}`,
      // The payer chosen for VietQR, or the only person on the bill; otherwise ask.
      payments: [{ person: state.payTo || (s.instruction.people.length === 1 ? s.instruction.people[0] : ""), amount: state.receipt.total || null }], ...data,
    });
  }
  closeBill();
  setPhoto(null);
  $("sentence").value = "";
  ledgerChanged(true);
  goTo($("step-ledger"));
});

$("next-bill").addEventListener("click", () => goTo($("step-photo")));

function editBill(b) {
  loadSeq++;
  closeBill();
  state.editing = b.id;
  $("sentence").value = b.sentence;
  loadReceipt(structuredClone(b.receipt), null, `Đang sửa “${b.label}” trong sổ: sửa, tính lại rồi bấm Cập nhật.`, null);
  openPlan(b.instruction, null); // as corrected by the user, not parsed again
  goTo($("step-receipt"));
  recheck();
}

function personSelect(value, placeholder, onchange) {
  const cur = value ? finalName(cleanName(value)) : "";
  return h("select", { "aria-label": placeholder, onchange: (e) => onchange(e.target.value) },
    h("option", { value: "", selected: !cur }, placeholder),
    people().map((n) => h("option", { value: n, selected: n === cur }, n)));
}

function billCard(b) {
  const remove = () => {
    if (!confirm(`Xóa “${b.label}” khỏi sổ?`)) return;
    ledger.bills = ledger.bills.filter((x) => x !== b);
    if (state.editing === b.id) closeBill();
    ledgerChanged(true);
  };
  const addPayer = () => {
    const left = b.receipt.total - b.payments.reduce((a, p) => a + (p.amount || 0), 0);
    b.payments.push({ person: "", amount: left > 0 ? left : null });
    ledgerChanged(true);
  };
  return h("div", { class: "bill" },
    h("div", { class: "head" },
      h("input", { value: b.label, "aria-label": "Tên bill", maxlength: "200", onchange: (e) => {
        b.label = e.target.value.trim() || "Bill";
        e.target.value = b.label;
        ledgerChanged();
      } }),
      h("span", { class: "total" }, vnd(b.receipt.total))),
    b.checkOk ? null : h("div", { class: "gap bad" }, "Hóa đơn này còn lệch lúc chia."),
    h("div", { class: "meta shares" }),
    h("div", { class: "meta" }, "Ai đã trả cho quán?"),
    b.payments.map((p, i) => h("div", { class: "money-row" },
      Object.assign(personSelect(p.person, "Ai trả?", (v) => { p.person = v; ledgerChanged(true); }),
        { className: !p.person && p.amount > 0 ? "need" : "" }),
      moneyInput(p.amount, (v) => { p.amount = v; ledgerChanged(); }, { "aria-label": "Số tiền trả quán" }),
      h("button", { class: "icon", "aria-label": "Xóa khoản trả", onclick: () => { b.payments.splice(i, 1); ledgerChanged(true); } }, "×"))),
    h("div", { class: "gap paid" }),
    h("div", { class: "row" },
      h("button", { class: "link", onclick: addPayer }, "+ Người trả"),
      h("button", { class: "link", onclick: () => editBill(b) }, "Sửa bill"),
      h("button", { class: "link", onclick: remove }, "Xóa bill")),
  );
}

function renderLedger() {
  show($("step-ledger"), ledger.bills.length > 0);
  $("bills").replaceChildren(...ledger.bills.map(billCard));
  $("transfers").replaceChildren(...ledger.transfers.map((t, i) => h("div", { class: "money-row" },
    personSelect(t.sender, "Ai đưa?", (v) => { t.sender = v; ledgerChanged(); }),
    h("span", { class: "arrow" }, "→"),
    personSelect(t.receiver, "Cho ai?", (v) => { t.receiver = v; ledgerChanged(); }),
    moneyInput(t.amount, (v) => { t.amount = v; ledgerChanged(); }, { "aria-label": "Số tiền đã chuyển" }),
    h("button", { class: "icon", "aria-label": "Xóa khoản chuyển", onclick: () => { ledger.transfers.splice(i, 1); ledgerChanged(true); } }, "×"))));
  renderPeople();
  renderChips();
}

function renderPeople() {
  const names = people();
  const merge = (from, into) => { ledger.merges[from] = into; ledgerChanged(true); };
  // Same letters without diacritics or case: offer to merge, into the spelling with diacritics.
  const marks = (n) => n.normalize("NFD").length;
  const pairs = names.flatMap((a, i) => names.slice(i + 1).filter((b) => fold(a) === fold(b))
    .map((b) => (marks(b) > marks(a) ? [a, b] : [b, a])));
  if (pairs.length) $("ledger-tools").open = true; // a likely double name is worth seeing
  let from = "", into = "";
  const extra = h("input", { class: "wide", placeholder: "Người trả giùm, không ăn", "aria-label": "Thêm người", maxlength: "60" });
  $("people").replaceChildren(...[
    h("div", {}, names.join(", ")),
    ...pairs.map(([a, b]) => h("button", { class: "chip", style: "margin-top:8px", onclick: () => merge(a, b) }, `Gộp “${a}” vào “${b}”?`)),
    names.length > 1 ? h("div", { class: "money-row" },
      personSelect("", "Gộp tên…", (v) => { from = v; }), h("span", { class: "arrow" }, "→"),
      personSelect("", "vào…", (v) => { into = v; }),
      h("button", { class: "secondary small", onclick: () => { if (from && into && from !== into) merge(from, into); } }, "Gộp")) : null,
    ...Object.entries(ledger.merges).map(([a, b]) => h("div", { class: "meta" }, `“${a}” tính là “${b}” `,
      h("button", { class: "link", onclick: () => { delete ledger.merges[a]; ledgerChanged(true); } }, "Tách ra"))),
    h("div", { class: "money-row" }, extra,
      h("button", { class: "secondary small", onclick: () => {
        const n = cleanName(extra.value);
        if (n && !people().includes(finalName(n))) { ledger.extra.push(n); ledgerChanged(true); }
      } }, "Thêm")),
  ].filter(Boolean));
}

function renderLedgerResult() {
  const r = ledgerResult;
  const out = $("settle");
  if (r.error) { showError(out, r.error); return; }
  r.bills.forEach((s, i) => {
    // Amounts that match once the payer is chosen: the only thing missing is who paid.
    const unnamed = ledger.bills[i]?.payments.filter((p) => !p.person && p.amount > 0).reduce((a, p) => a + p.amount, 0) ?? 0;
    s.needPayer = !s.ok && unnamed > 0 && Math.abs(s.gap - unnamed) <= PAYMENT_TOLERANCE;
    const card = $("bills").children[i];
    card.querySelector(".shares").textContent = "Mỗi người: " + Object.entries(s.shares).map(([p, a]) => `${p} ${vnd(a)}`).join(" · ");
    const gap = card.querySelector(".gap.paid");
    gap.className = "gap paid " + (s.ok ? "ok" : "bad");
    gap.textContent = s.ok ? "Đã trả đủ" : s.needPayer ? "Chọn ai đã trả cho quán" : s.gap > 0 ? `Còn thiếu ${vnd(s.gap)}, chưa rõ ai trả` : `Trả dư ${vnd(-s.gap)} so với bill`;
  });
  if (!r.ok) {
    const labels = (f) => r.bills.filter((s) => !s.ok && f(s)).map((s) => `“${s.label}”`).join(", ");
    const bad = labels((s) => !s.needPayer), need = labels((s) => s.needPayer);
    out.replaceChildren(h("div", { class: "banner warn" },
      bad ? `Chưa tính được: tiền trả quán chưa khớp ở ${bad}.` : "",
      need ? `${bad ? " " : ""}Chọn ai đã trả cho quán ở ${need} để tính ai nợ ai.` : ""));
    return;
  }
  const word = (b) => (b > 0 ? `được nhận ${vnd(b)}` : b < 0 ? `phải đưa ${vnd(-b)}` : "xong");
  const settled = (t) => (e) => {
    e.target.disabled = true; // a double tap must not count the money twice
    ledger.transfers.push({ ...t });
    ledgerChanged(true);
  };
  const transferRow = (t) => {
    let qr = [null, null];
    if (accountOf(t.receiver)) qr = qrToggle(t.sender, t.receiver, t.amount, `AiTra ${t.sender} trả ${t.receiver}`);
    else {
      const box = h("div", { class: "hidden" }, accountForm(t.receiver));
      qr = [h("button", { class: "link", onclick: () => show(box, box.classList.contains("hidden")) }, "Tài khoản nhận"), box];
    }
    return [h("div", { class: "settle" },
      h("div", {}, h("b", {}, t.sender), " chuyển ", h("b", {}, t.receiver), h("div", { class: "amount" }, vnd(t.amount))),
      h("div", { class: "row" }, qr[0], h("button", { class: "secondary small", onclick: settled(t) }, "Đã chuyển"))), qr[1]];
  };
  out.replaceChildren(
    ...(r.settle_up.length ? r.settle_up.flatMap(transferRow)
      : [h("div", { class: "banner ok" }, "Không ai nợ ai.")]),
    h("details", { class: "person" }, h("summary", {}, "Cách tính từng người"),
      h("div", { class: "breakdown" }, r.balances.flatMap((b) => [
        h("span", {}, h("b", {}, b.person), ` · ăn ${vnd(b.share)} · trả quán ${vnd(b.paid)}`
          + (b.credited !== b.paid ? ` (tính ${vnd(b.credited)} do làm tròn bill)` : "")
          + (b.sent ? ` · đã đưa ${vnd(b.sent)}` : "") + (b.received ? ` · đã nhận ${vnd(b.received)}` : "")),
        h("span", {}, word(b.balance))]))),
  );
}

// structure: rows or names changed, so draw the fields again; otherwise only the answers change.
async function ledgerChanged(structure = false) {
  storeLedger();
  if (structure) renderLedger();
  const seq = ++ledgerSeq;
  let r;
  try {
    r = await postJSON("/api/ledger", {
      bills: ledger.bills.map((b) => ({ label: b.label, receipt: b.receipt, instruction: b.instruction, payments: b.payments.filter(paymentDone) })),
      transfers: ledger.transfers.filter(transferDone), merges: ledger.merges });
  } catch (e) { r = { error: e.message }; }
  if (seq !== ledgerSeq) return; // a newer change is on its way
  ledgerResult = r;
  renderLedgerResult();
}

$("add-transfer").addEventListener("click", () => { ledger.transfers.push({ sender: "", receiver: "", amount: null }); ledgerChanged(true); });
$("clear-ledger").addEventListener("click", () => {
  if (!confirm("Xóa cả sổ? Không khôi phục được.")) return;
  ledger = emptyLedger();
  if (state.editing) closeBill();
  ledgerChanged(true);
});

// ---------------------------------------------------------------- an old page after an update
// The script's URL holds the version it was served with; /api/health gives the laptop's. A tab left
// open while the app was updated says so, instead of running old code against the new laptop. The
// bill being worked on and the ledger are in localStorage, so a reload loses nothing but the photo.
const PAGE_VERSION = new URL(document.currentScript?.src || location.href).searchParams.get("v");
function checkVersion(hlth) {
  show($("stale"), !!(PAGE_VERSION && hlth?.page && hlth.page !== PAGE_VERSION));
}
document.addEventListener("visibilitychange", async () => {
  if (document.visibilityState !== "visible") return;
  try { checkVersion(await api("/api/health")); } catch { /* laptop away: the jobs code says so */ }
});
$("reload").addEventListener("click", () => location.reload());

// ---------------------------------------------------------------- settings: theme
// theme.js, loaded at the top of the page, applies the choice before the first paint. A laptop that does
// not serve it yet gets the same rules here, after load.
const theme = window.aitraTheme || (() => {
  const KEY = "aitra-theme-v1", CHOICES = ["auto", "light", "dark"];
  const media = window.matchMedia?.("(prefers-color-scheme: dark)");
  const choice = () => { let v = null; try { v = localStorage.getItem(KEY); } catch { /* off */ } return CHOICES.includes(v) ? v : "auto"; };
  const apply = () => {
    const c = choice(), t = c === "auto" ? (media?.matches ? "dark" : "light") : c;
    document.documentElement.setAttribute("data-theme", t);
    document.documentElement.setAttribute("data-theme-choice", c);
    document.querySelectorAll('meta[name="theme-color"]').forEach((m) => m.setAttribute("content", t === "dark" ? "#202020" : "#f3f3f3"));
    return t;
  };
  const set = (c) => { try { localStorage.setItem(KEY, CHOICES.includes(c) ? c : "auto"); } catch { /* this visit only */ } return apply(); };
  apply();
  media?.addEventListener?.("change", apply);
  return { KEY, choice, set, apply };
})();

function setSettingsOpen(on) {
  show($("settings"), on);
  $("settings-btn").setAttribute("aria-expanded", String(on));
  if (on) document.querySelector(`#settings input[value="${theme.choice()}"]`).checked = true;
}
$("settings-btn").addEventListener("click", () => setSettingsOpen($("settings").classList.contains("hidden")));
document.querySelectorAll('#settings input[name="theme"]').forEach((r) => r.addEventListener("change", () => theme.set(r.value)));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("settings").classList.contains("hidden")) { setSettingsOpen(false); $("settings-btn").focus(); }
});

// ---------------------------------------------------------------- init
(async () => {
  loadLedger();
  loadAccounts();
  renderChips();
  if (ledger.bills.length) ledgerChanged(true);
  startScreens(restoreBill());
  try {
    const hlth = await api("/api/health");
    checkVersion(hlth);
    watchModels(hlth);
    const chain = (es) => es.map((e) => tag(e.name)).join(" → ");
    $("engines").textContent = `đọc: ${chain(hlth.readers)} · hiểu câu: ${chain(hlth.parsers)}`;
    Object.assign(firstEngine, { read: hlth.readers[0]?.name ?? null, split: hlth.parsers[0]?.name ?? null });
    banks = await api("/api/banks");
    if (state.split) renderPay(); // bank names, if a bill was restored before the list came
    if (ledgerResult?.ok) renderLedgerResult();
    const demos = await api("/api/demo");
    $("demo").replaceChildren(...demos.map((d) => h("option", { value: d.name }, d.label)));
  } catch (e) {
    $("engines").textContent = "không kết nối được máy chủ";
  }
})();
