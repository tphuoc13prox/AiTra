"use strict";
// The whole page: one bill (photo -> check -> sentence -> amounts) and the ledger of several bills.
// All money is computed by the server; this file only keeps state and draws it.

const $ = (id) => document.getElementById(id);
const nf = new Intl.NumberFormat("vi-VN");
const vnd = (n) => nf.format(Math.round(n)) + " ₫";
const vnd2 = (n) => new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 2 }).format(n) + " ₫";
const show = (el, on) => el.classList.toggle("hidden", !on);
const goTo = (el, block = "start") => el.scrollIntoView({ behavior: "smooth", block });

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
  accepted: false, editing: null, undo: null, job: null,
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
      : `${doing}… ${s} giây` + (s < 60 ? ` (${usual})` : "");
const GONE = "Laptop không còn giữ kết quả này: app đã khởi động lại, hoặc đã quá lâu. ";

// The bill being worked on, kept on this device: a locked phone may reload the page.
const DRAFT = "aitra-bill-v1";
const DRAFT_HOURS = 12;
function saveBill() {
  try {
    if (!state.receipt && !state.job) { localStorage.removeItem(DRAFT); return; }
    const { receipt, check, plan, parse, accepted, editing, job } = state;
    localStorage.setItem(DRAFT, JSON.stringify({ at: Date.now(), receipt, check, plan, parse, accepted, editing, job,
      sentence: $("sentence").value, readInfo: $("read-info").textContent }));
  } catch { /* private mode: only a reload loses the bill */ }
}

function restoreBill() {
  let d = null;
  try { d = JSON.parse(localStorage.getItem(DRAFT)); } catch { /* damaged: start empty */ }
  if (!d || !(Date.now() - d.at < DRAFT_HOURS * 3600e3)) return;
  try {
    $("sentence").value = d.sentence || "";
    if (d.receipt) {
      state.editing = ledger.bills.some((b) => b.id === d.editing) ? d.editing : null;
      loadReceipt(d.receipt, d.check, d.readInfo, null);
      if (d.plan) openPlan(d.plan, d.parse);
      recheck();
      state.accepted = !!d.accepted;
    }
    const job = d.job && { id: d.job.id, state: "running", resumed: true, seconds: (Date.now() - d.at) / 1000 };
    if (d.job?.kind === "read") waitForRead(job);
    else if (job && d.receipt) waitForSentence(job, !!d.accepted);
    saveBill();
  } catch (e) { // saved by another version of this page
    console.error(e);
    localStorage.removeItem(DRAFT);
    closeBill();
  }
}

function busy(btn, on, label) {
  if (on) { btn.dataset.label = btn.textContent; btn.disabled = true; btn.replaceChildren(h("span", { class: "spinner" }), " " + label); }
  else { btn.disabled = false; btn.textContent = btn.dataset.label; }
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
function setPhoto(file) {
  if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
  state.file = file || null;
  state.photoUrl = file ? URL.createObjectURL(file) : null;
  $("read-btn").disabled = !file;
  if (file) $("preview").src = state.photoUrl;
  else { $("preview").removeAttribute("src"); $("file").value = ""; }
  show($("preview"), !!file);
  show($("upload-hint"), !file);
}

$("file").addEventListener("change", (e) => { if (e.target.files[0]) setPhoto(e.target.files[0]); });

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
      + (next.length ? `Ảnh sẽ được đọc bằng cách dự phòng (${next.join(", ")}), dễ sai hơn.` : "Hãy nhập tay, hoặc xem lỗi trong cửa sổ PowerShell trên laptop.")));
  }
  if (has(hlth.parsers, "failed")) {
    lines.push(h("div", { class: "banner err" }, "Không nạp được model hiểu câu. Câu sẽ được đọc bằng luật: kiểm tra lại người và món."));
  }
  $("model-status").replaceChildren(...lines);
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
  const photoUrl = job ? null : state.photoUrl;
  busy(btn, true, "Đang đọc…");
  try {
    if (!job) {
      const fd = new FormData();
      fd.append("image", state.file);
      job = await sendJob("/api/jobs/read", { method: "POST", body: fd });
      if (!current()) return;
    }
    state.job = { kind: "read", id: job.id };
    saveBill();
    const r = await followJob(job, current, (s, ok) => { btn.textContent = waitText("read", "Đang đọc", "thường dưới 1 phút")(s, ok); });
    if (!r) return;
    state.job = null;
    loadReceipt(r.receipt, r.check, engineLine("Đọc bởi", r), photoUrl);
  } catch (e) {
    if (!current()) return;
    state.job = null;
    saveBill();
    if (e.gone) readFailed(GONE + (state.file ? "" : "Hãy chụp hoặc chọn lại ảnh."), state.file
      ? ["Gửi lại ảnh", () => waitForRead(null)] : ["Chọn lại ảnh", () => goTo($("step-photo"))]);
    else readFailed(e.message);
  } finally {
    delete btn.dataset.busy;
    busy(btn, false);
    btn.disabled = !state.file;
  }
}

function readFailed(msg, retry) {
  show($("step-receipt"), true);
  show($("receipt-table"), false);
  show($("photo"), false);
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
function engineLine(label, r) {
  const failed = (r.attempts || []).filter((a) => !a.ok).map((a) => a.engine);
  const ms = Object.entries(r.timings_ms || {}).filter(([k, v]) => k !== "load" && v > 0)
    .map(([, v]) => v).reduce((a, b) => a + b, 0);
  return `${label} ${tag(r.engine)}` + (failed.length ? ` (dự phòng: ${failed.map(tag).join(", ")} lỗi)` : "")
    + ` · ${Math.round(ms)} ms` + (r.timings_ms?.load ? ` (nạp model ${Math.round(r.timings_ms.load)} ms)` : "");
}

function closeBill() {
  recheckSeq++;
  Object.assign(state, { receipt: null, check: null, editing: null, undo: null, job: null });
  dropPlan();
  for (const id of ["step-receipt", "step-sentence"]) show($(id), false);
}

function loadReceipt(receipt, check, readInfo, photoUrl) {
  Object.assign(state, { receipt, check, undo: null });
  dropPlan();
  $("read-info").textContent = readInfo || "";
  show($("photo"), !!photoUrl);
  $("photo").open = false;
  if (photoUrl) $("photo-img").src = photoUrl;
  for (const id of ["receipt-table", "step-receipt", "step-sentence"]) show($(id), true);
  renderChips();
  renderReceipt();
  saveBill();
  goTo($("step-receipt"));
}

$("photo-img").addEventListener("click", (e) => e.target.classList.toggle("zoom"));

// A new sentence or another bill: the assignment no longer belongs to it.
function dropPlan() {
  parseSeq++;
  if (state.job?.kind === "split") state.job = null;
  Object.assign(state, { parse: null, plan: null, accepted: false });
  show($("sentence-msg"), false);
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
  if (s.field === "item") return `Dòng “${r.items[s.index].name}” có thể bị đọc sai: ${vnd(s.current)} → ${vnd(s.suggested)}?`;
  if (s.field === "missing_item") return `Có thể thiếu một dòng trị giá ${vnd(s.suggested)}.`;
  if (s.field === "vat_included") return s.suggested ? "Có thể VAT đã gồm trong giá món?" : "Có thể VAT chưa gồm trong giá món (phải cộng thêm)?";
  return `${FIELD_LABELS[s.field]} có thể bị đọc sai: ${vnd(s.current ?? 0)} → ${vnd(s.suggested)}?`;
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

  for (const i of c.line_warnings) renderLineHint(i, rows[i]);

  const bad = Math.abs(c.total_diff) > c.tolerance ? "bad" : "";
  $("sums").replaceChildren(
    h("span", {}, "Cộng các món"), h("span", {}, vnd(c.items_sum)),
    h("span", {}, "Tính ra phải trả"), h("span", {}, vnd(c.computed_total)),
    h("span", { class: bad }, "Tổng trên hóa đơn"), h("span", { class: bad }, vnd(r.total)),
  );

  if (c.ok) {
    const n = c.line_warnings.length;
    $("check-banner").replaceChildren(n
      ? h("div", { class: "banner warn" }, `Tổng tiền khớp, nhưng ${n} dòng có số lượng × đơn giá không ra thành tiền.`)
      : h("div", { class: "banner ok" }, "✓ Tổng tiền khớp. Phép cộng không kiểm được số lượng, hãy liếc qua với ảnh."));
    return;
  }
  const top = c.suspects[0];
  const advice = top && top.full_fix ? "Hãy sửa dòng bị đọc sai."
    : "Nhiều chỗ có thể bị đọc sai: hãy so từng dòng với ảnh, hoặc chụp lại ảnh rõ hơn.";
  $("check-banner").replaceChildren(h("div", { class: "banner warn" }, h("b", {}, `⚠ Hóa đơn chưa khớp: ${mismatchText(c)}. `), advice));
  if (!top) return;
  if (top.field === "item") rows[top.index]?.classList.add("suspect");
  else $("totals").querySelector(`tr[data-field="${top.field === "vat_included" ? "vat" : top.field}"]`)?.classList.add("suspect");
  $("suggest").replaceChildren(
    h("p", {}, suspectText(top)),
    h("div", { class: "row" },
      h("button", { class: "small", onclick: () => applySuspect(top) }, "Sửa theo gợi ý"),
      c.suspects.slice(1, 3).map((s) => h("button", { class: "secondary small", onclick: () => applySuspect(s), title: suspectText(s) },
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
          if (q > 0 && Number.isFinite(q)) it.quantity = q;
          e.target.value = qtyText(it);
          recheck();
        } })),
      h("td", { class: "amt" }, moneyInput(it.amount, (v) => { it.amount = v ?? 0; recheck(); }, { "aria-label": "Thành tiền" })),
      h("td", { class: "del" }, h("button", { class: "icon", disabled: only, "aria-label": `Xóa dòng ${it.name}`, onclick: () => deleteLine(i) }, "×")),
    )),
    h("tr", {}, h("td", { colspan: "4" }, h("button", { class: "link", id: "add-line", onclick: addLine }, "+ Thêm dòng"))),
  );
  const row = (field, cls = "") => h("tr", { class: cls, "data-field": field },
    h("td", { class: "label", colspan: "2" }, FIELD_LABELS[field],
      field === "vat" ? h("label", { class: "vatinc" },
        h("input", { type: "checkbox", checked: !!r.vat_included, onchange: (e) => { r.vat_included = e.target.checked; recheck(); } }),
        "đã gồm trong giá") : null),
    h("td", { class: "amt" }, moneyInput(r[field], (v) => {
      r[field] = field === "subtotal" ? v : (v ?? 0);
      recheck();
    }, { "aria-label": FIELD_LABELS[field] })),
    h("td", {}),
  );
  $("totals").replaceChildren(row("subtotal", "sep"), row("discount"), row("service_fee"), row("vat"), row("total", "sep"));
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

function message(box, ...nodes) {
  box.replaceChildren(h("div", { class: "banner err" }, nodes));
  show(box, true);
  goTo(box, "center");
}

function askMismatch(box, c, goOn) {
  state.check = c;
  renderCheck();
  message(box,
    h("b", {}, "Hóa đơn chưa khớp nên chưa chia. "),
    `Đang lệch: ${mismatchText(c)}. Nếu vẫn chia, số tiền mỗi người có thể sai.`,
    h("div", { class: "row", style: "margin-top:10px" },
      h("button", { onclick: () => { show(box, false); goTo($("step-receipt")); } }, "Sửa hóa đơn"),
      h("button", { class: "secondary", onclick: () => { state.accepted = true; goOn(); } }, `Vẫn chia theo tổng ${vnd(state.receipt.total)}`)));
}

async function parseSentence(accepted) {
  const sentence = $("sentence").value.trim();
  const box = $("sentence-msg");
  dropPlan();
  state.accepted = accepted;
  if (!sentence) { message(box, "Hãy viết một câu: ai đi ăn, ai ăn món nào, ai bao.", chooseByHand()); return; }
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
const planUi = { open: null, confirmed: new Set() }; // expanded line; names the user said are one person

function openPlan(instruction, parse) {
  state.plan = structuredClone(instruction);
  state.parse = parse;
  planUi.open = null;
  planUi.confirmed.clear();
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
  dropSplit();
  renderPlan();
}

function addPerson(name) {
  const n = cleanName(name);
  if (!n || state.plan.people.includes(n)) return;
  state.plan.people.push(n);
  planUi.confirmed.add(n); // typed by the user: no need to ask if it is one person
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

function whoButtons(selected, onpick) {
  return h("div", { class: "who" }, state.plan.people.map((p) => h("button", {
    "aria-pressed": String(selected.includes(p)),
    onclick: () => { const next = toggle(selected, p); if (next.length) { onpick(next); planChanged(); } },
  }, p)));
}

function planLine(it, i) {
  const a = assignmentOf(i);
  const counts = a && (a.units || a.weights);
  const owners = h("span", { class: "owners" + (a ? "" : " rest") }, ownersText(i));
  // Named dishes went to people and this one was never mentioned: sharing it is our convention, not the user's words.
  const silent = !a && state.parse && state.plan.assignments.length > 0 && !state.parse.names.rest_said;
  const rest = restPeople();
  const note = silent ? h("span", { class: "unsaid" }, "Không nhắc tới, đang "
    + (rest.length === 1 ? `tính cho ${rest[0]}` : `chia đều cho ${rest.length === state.plan.people.length ? "cả nhóm" : rest.join(", ")}`)) : null;
  if (note) { owners.textContent = "Sửa"; owners.classList.remove("rest"); } // the note already says who
  const el = h("details", { class: "plan-line", open: planUi.open === i, ontoggle: () => {
    if (el.open) planUi.open = i; else if (planUi.open === i) planUi.open = null;
  } }, h("summary", {}, h("span", {}, it.name + (it.quantity === 1 ? "" : ` × ${nf.format(it.quantity)}`), note), owners));
  if (counts) {
    const now = new Map(a.people.map((p, k) => [p, counts[k]]));
    el.append(h("div", { class: "counts" }, state.plan.people.flatMap((p) => [h("span", {}, p), h("input", {
      inputmode: "decimal", "aria-label": `Số phần của ${p}`, value: now.has(p) ? String(now.get(p)).replace(".", ",") : "",
      onfocus: (e) => e.target.select(),
      onchange: (e) => { // keep the fields, so the keyboard stays open for the next person
        const n = Number(e.target.value.replace(",", "."));
        now.set(p, n > 0 && Number.isFinite(n) ? n : 0);
        e.target.value = now.get(p) ? String(now.get(p)).replace(".", ",") : "";
        setCounts(i, state.plan.people.map((x) => [x, now.get(x) ?? 0]));
        owners.textContent = ownersText(i);
        dropSplit();
        renderPlanQuestions();
      } })])));
  } else {
    el.append(whoButtons(a ? a.people : restPeople(), (next) => setAssignment(i, { people: next })));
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
  const name = h("input", { class: "wide", placeholder: "Thêm người", "aria-label": "Thêm người", maxlength: "60",
    onkeydown: (e) => { if (e.key === "Enter") addPerson(name.value); } });
  const full = plan.treats.find((t) => !t.covers && !t.items);
  $("plan").replaceChildren(...[
    state.parse?.by_rules ? h("div", { class: "banner warn" }, h("b", {}, "Đọc bằng luật, không phải model: "), "kiểm tra lại người và món.") : null,
    h("div", { id: "plan-questions" }),
    h("div", { class: "meta" }, "Người ăn (chạm × để bỏ)"),
    h("div", { class: "who" }, plan.people.map((p) => h("button", { "aria-label": `Bỏ ${p}`, disabled: plan.people.length < 2, onclick: () => replacePerson(p, []) }, p, h("span", { class: "x" }, "×")))),
    h("div", { class: "money-row" }, name, h("button", { class: "secondary small", onclick: () => addPerson(name.value) }, "Thêm")),
    ...(plan.people.length ? [
      h("div", { class: "meta" }, "Các món còn lại (không ghi riêng) chia cho"),
      whoButtons(restPeople(), setRest),
      h("div", { class: "meta", style: "margin-bottom:6px" }, "Từng món (chạm để sửa)"),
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
    r.check.ok ? null : h("div", { class: "banner warn" }, `⚠ Hóa đơn chưa khớp (${mismatchText(r.check)}): đang chia theo tổng in trên hóa đơn, số tiền có thể sai.`),
    ...shares,
    r.instruction.treats.length ? h("div", { class: "meta" }, r.instruction.treats.map(treatText).join("; ")) : null,
    h("div", { class: "meta" }, `Tổng hóa đơn ${vnd(res.total)} · làm tròn ${diff >= 0 ? "+" : "−"}${vnd(Math.abs(diff))}`),
    h("div", { class: "meta" }, state.parse ? engineLine("Hiểu câu bởi", state.parse) : "Người và món chọn bằng tay"),
  ].filter(Boolean));
  $("save-bill").textContent = state.editing ? "Cập nhật bill trong sổ" : "Lưu vào sổ nhiều bill";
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
      payments: [{ person: "", amount: state.receipt.total || null }], ...data,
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
    b.checkOk ? null : h("div", { class: "gap bad" }, "⚠ Hóa đơn này chưa khớp lúc chia."),
    h("div", { class: "meta shares" }),
    h("div", { class: "meta" }, "Ai đã trả cho quán?"),
    b.payments.map((p, i) => h("div", { class: "money-row" },
      personSelect(p.person, "Ai trả?", (v) => { p.person = v; ledgerChanged(); }),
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
    const card = $("bills").children[i];
    card.querySelector(".shares").textContent = "Mỗi người: " + Object.entries(s.shares).map(([p, a]) => `${p} ${vnd(a)}`).join(" · ");
    const gap = card.querySelector(".gap.paid");
    gap.className = "gap paid " + (s.ok ? "ok" : "bad");
    gap.textContent = s.ok ? "✓ Đã trả đủ" : s.gap > 0 ? `Còn thiếu ${vnd(s.gap)}, chưa rõ ai trả` : `Trả dư ${vnd(-s.gap)} so với bill`;
  });
  if (!r.ok) {
    const bad = r.bills.filter((s) => !s.ok).map((s) => `“${s.label}”`).join(", ");
    out.replaceChildren(h("div", { class: "banner warn" }, `Chưa tính được: tiền trả quán chưa khớp ở ${bad}.`));
    return;
  }
  const word = (b) => (b > 0 ? `được nhận ${vnd(b)}` : b < 0 ? `phải đưa ${vnd(-b)}` : "xong");
  const settled = (t) => (e) => {
    e.target.disabled = true; // a double tap must not count the money twice
    ledger.transfers.push({ ...t });
    ledgerChanged(true);
  };
  out.replaceChildren(
    ...(r.settle_up.length ? r.settle_up.map((t) => h("div", { class: "settle" },
      h("div", {}, h("b", {}, t.sender), " chuyển ", h("b", {}, t.receiver), h("div", { class: "amount" }, vnd(t.amount))),
      h("button", { class: "secondary small", onclick: settled(t) }, "Đã chuyển")))
      : [h("div", { class: "banner ok" }, "✓ Không ai nợ ai.")]),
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

// ---------------------------------------------------------------- init
(async () => {
  loadLedger();
  renderChips();
  if (ledger.bills.length) ledgerChanged(true);
  restoreBill();
  try {
    const hlth = await api("/api/health");
    watchModels(hlth);
    const chain = (es) => es.map((e) => tag(e.name)).join(" → ");
    $("engines").textContent = `đọc: ${chain(hlth.readers)} · hiểu câu: ${chain(hlth.parsers)}`;
    const demos = await api("/api/demo");
    $("demo").replaceChildren(...demos.map((d) => h("option", { value: d.name }, d.label)));
  } catch (e) {
    $("engines").textContent = "không kết nối được máy chủ";
  }
})();
