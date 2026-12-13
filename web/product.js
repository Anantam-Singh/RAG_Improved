/* PrecisionRAG — the product views: Ask (cited answers) and Library (your documents).
   Uses helpers from app.js: api, qs, esc, S (index + health), VIEWS, loadHealth. */
"use strict";

const P = { q: "", scope: null, last: null, busy: false, cfg: null, docs: null, jobs: [], filter: "" };
const ICON = {
  send: '<svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h13M13 6l6 6-6 6"/></svg>',
  up: '<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4M6 10l6-6 6 6"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>',
  warn: '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5M8.5 11h5"/></svg>',
  lock: '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>',
  x: '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M6 6l12 12M18 6 6 18"/></svg>',
};
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((r) => setTimeout(r, reduced ? 0 : ms));
const ago = (iso) => {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
};

function toast(msg, kind = "") {
  const box = document.getElementById("toasts"), t = document.createElement("div");
  t.className = `toast ${kind}`; t.textContent = msg; box.appendChild(t);
  setTimeout(() => { t.classList.add("out"); setTimeout(() => t.remove(), 320); }, 3800);
}

async function loadCfg() {
  if (!P.cfg) P.cfg = await api("/config").catch(() => ({ auth_required: false, allowed_types: [], max_upload_mb: 25 }));
  return P.cfg;
}
async function libraryCount() {
  try {
    const m = await api(`/meta?${qs({ index: "100k" })}`);
    return (m.corpus || []).find((c) => c.value === "internal")?.count || 0;
  } catch { return 0; }
}

/* a soft light that follows the pointer inside an element (sets --mx/--my) */
function glow(el) {
  el.addEventListener("pointermove", (e) => {
    const r = el.getBoundingClientRect();
    el.style.setProperty("--mx", `${e.clientX - r.left}px`); el.style.setProperty("--my", `${e.clientY - r.top}px`);
    el.style.setProperty("--glow", 1);
  });
  el.addEventListener("pointerleave", () => el.style.setProperty("--glow", 0));
}
/* a slight 3D tilt toward the pointer */
function tilt(el, max = 4) {
  if (reduced) return;
  el.addEventListener("pointermove", (e) => {
    const r = el.getBoundingClientRect(), x = (e.clientX - r.left) / r.width - 0.5, y = (e.clientY - r.top) / r.height - 0.5;
    el.style.transform = `perspective(700px) rotateX(${(-y * max).toFixed(2)}deg) rotateY(${(x * max).toFixed(2)}deg) translateY(-2px)`;
  });
  el.addEventListener("pointerleave", () => { el.style.transform = ""; });
}

/* ================================================================= ASK */
const EXAMPLES_MINE = ["How many days do I have to return an item?", "Is water damage covered by the warranty?", "How many remote days are allowed?"];
const EXAMPLES_WEB = ["what do the folds in the mitochondria membranes do", "how long does it take to boil an egg", "what is the capital of australia", "who wrote the declaration of independence"];

VIEWS.ask = async (el) => {
  if (P.scope == null) P.scope = (await libraryCount()) > 0 ? "mine" : "all";
  const compact = !!P.last;
  const ex = P.scope === "mine" ? EXAMPLES_MINE : EXAMPLES_WEB;
  el.innerHTML = `
  <section class="hero">
    ${compact ? "" : `<span class="eyebrow">Hybrid search · cross-encoder re-ranking · <b>cited answers</b></span>
    <h1>Ask your documents.<br><span class="refract">Get answers you can check.</span></h1>
    <p class="lede">Every answer quotes its sources. When nothing in your documents answers the question, you are told so, and nothing is made up.</p>`}
    <div class="lens" id="lens">
      <form id="ask-form">
        <textarea id="ask-q" rows="1" placeholder="${P.scope === "mine" ? "Ask about your documents…" : "Ask anything…"}" aria-label="Your question">${esc(P.q)}</textarea>
        <button class="ask-btn" id="ask-go" type="submit" aria-label="Ask">${ICON.send}</button>
      </form>
      <div class="lens-bar">
        <div class="seg small" id="scope" role="radiogroup" aria-label="Where to look">
          <button type="button" data-scope="mine" class="${P.scope === "mine" ? "on" : ""}">My documents</button>
          <button type="button" data-scope="all" class="${P.scope === "all" ? "on" : ""}">Everything</button>
        </div>
        <span>${P.scope === "mine" ? `Your library · <a href="#library">add documents</a>` : `Your library + ${S.index === "500k" ? "500,000" : "100,000"} MS MARCO web passages`}</span>
      </div>
    </div>
    ${compact ? "" : `<div class="suggest" id="suggest">${ex.map((q) => `<button type="button">${esc(q)}</button>`).join("")}</div>`}
  </section>
  <section id="ask-out"></section>`;

  const ta = document.getElementById("ask-q"), lens = document.getElementById("lens");
  glow(lens);
  const fit = () => { ta.style.height = "auto"; ta.style.height = Math.min(ta.scrollHeight, 160) + "px"; };
  ta.addEventListener("input", fit); fit();
  ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); document.getElementById("ask-form").requestSubmit(); } });
  document.getElementById("ask-form").onsubmit = (e) => { e.preventDefault(); P.q = ta.value.trim(); if (P.q) ask(); };
  document.getElementById("scope").onclick = (e) => {
    const b = e.target.closest("button"); if (!b || b.dataset.scope === P.scope) return;
    P.scope = b.dataset.scope; P.q = ta.value; VIEWS.ask(el);
  };
  document.getElementById("suggest")?.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    ta.value = P.q = b.textContent; ask();
  });
  if (P.last) paintAnswer(P.last, false); else if (!compact) ta.focus({ preventScroll: true });
};

async function ask() {
  if (P.busy) return;
  P.busy = true;
  const go = document.getElementById("ask-go"); if (go) go.disabled = true;
  const out = document.getElementById("ask-out");
  // drop the big headline once there is an answer to look at
  if (!P.last) { P.last = { pending: true }; await VIEWS.ask(document.getElementById("view")); }
  const out2 = document.getElementById("ask-out") || out;
  out2.innerHTML = `<div class="qa"><div class="card"><div class="skeleton line" style="width:70%"></div><div class="skeleton line"></div><div class="skeleton line" style="width:85%"></div><div class="skeleton line" style="width:60%"></div></div>
    <div class="sources">${"<div class='skeleton'></div>".repeat(3)}</div></div>`;
  const index = P.scope === "mine" ? "100k" : S.index;
  const params = { q: P.q, mode: "hybrid_rerank", index, ...(P.scope === "mine" ? { corpus: "internal" } : {}) };
  const t0 = performance.now();
  try {
    const res = await api(`/answer?${qs(params)}`);
    P.last = { ...res, q: P.q, wall: performance.now() - t0 };
    paintAnswer(P.last, true);
  } catch (e) {
    P.last = null;
    out2.innerHTML = `<div class="error">${esc(e.message)}${/429/.test(e.message) ? "" : " — is the server running?"}</div>`;
  } finally {
    P.busy = false;
    const g = document.getElementById("ask-go"); if (g) g.disabled = false;
  }
}

function citeHtml(text) {
  // escape, wrap words for the reveal, then turn [n] into buttons that point at source n
  let i = 0;
  const words = esc(text).split(/(\s+)/).map((w) => {
    if (/^\s+$/.test(w) || !w) return w;
    const withCites = w.replace(/\[(\d{1,2})\]/g, '<button type="button" class="cite" data-n="$1" aria-label="Source $1">$1</button>');
    return `<span class="w" style="animation-delay:${Math.min(i++ * 18, 1400)}ms">${withCites}</span>`;
  });
  return words.join("");
}

function gauge(top, thr) {
  const prob = thr > 0 && thr < 1.5;            // bge re-ranker scores are 0…1; MiniLM scores are logits
  const lo = prob ? 0 : -12, hi = prob ? 1 : 12;
  const pos = (v) => Math.max(0, Math.min(1, (v - lo) / (hi - lo))) * 100;
  return `<div class="gauge"><div class="gauge-track"><div class="gauge-fill" style="width:${pos(top)}%"></div>
    <div class="gauge-mark" style="left:${pos(thr)}%" title="threshold ${thr}"></div></div>
    <div class="gauge-labels"><span>best match ${top.toFixed(prob ? 3 : 2)}</span><span>needed ${thr}</span></div></div>`;
}

function paintAnswer(r, animate) {
  const out = document.getElementById("ask-out");
  if (!out || !r || r.pending) return;
  const s = r.search || {}, hits = s.hits || [], pr = s.params || {};
  const tm = s.timings_ms || {};
  let body;
  if (r.abstained) {
    body = `<div class="abstain"><div class="ring">${ICON.warn}</div><div>
      <h3>Not in ${P.scope === "mine" ? "your documents" : "the indexed sources"}</h3>
      <p>The closest passages do not answer this question, so no answer was written. Try rephrasing, ${P.scope === "mine" ? "search everything, or add the right document to your library" : "or add a document that covers it"}.</p>
      ${pr.top_score != null ? gauge(pr.top_score, pr.abstain_below) : ""}</div></div>`;
  } else if (r.answer) {
    body = `<p class="ans-text" id="ans-text">${animate ? citeHtml(r.answer) : citeHtml(r.answer).replace(/ class="w" style="[^"]*"/g, "")}</p>`;
  } else {
    body = `<div class="callout warn"><b>No AI answer.</b> ${esc(r.error || "The language model is not configured.")} The best passages are on the right.</div>`;
  }
  const meta = [
    r.abstained ? '<span class="chip warn">no answer · nothing made up</span>' : r.answer ? `<span class="chip good">answered from ${hits.length} sources</span>` : "",
    tm.total != null ? `<span class="chip">search ${Math.round(tm.total)} ms</span>` : "",
    r.ms ? `<span class="chip">answer ${(r.ms / 1000).toFixed(1)} s</span>` : "",
  ].join("");
  out.innerHTML = `<div class="qa">
    <div class="card qa-answer"><p class="q-echo">${esc(r.q)}</p><div class="ans-meta">${meta}</div>${body}</div>
    <div><div class="sources-head"><h2>Sources</h2><span class="rr-state" id="rr-state"><i></i><span>first pass</span></span></div>
      <div class="sources" id="sources">${hits.length ? "" : '<div class="empty">No passages found. Add documents in the <a href="#library">Library</a>.</div>'}</div></div></div>`;
  out.querySelectorAll(".cite").forEach((b) => b.onclick = () => focusSource(+b.dataset.n));
  if (hits.length) rerankReveal(hits, animate && hits.every((h) => h.fused_rank != null));
}

function srcCard(h, shownRank) {
  const internal = h.corpus === "internal";
  const label = h.title || (internal ? h.doc_id : h.source);
  const part = h.n_chunks > 1 ? `<span class="chip">part ${h.chunk + 1} of ${h.n_chunks}</span>` : "";
  const delta = h.fused_rank != null ? h.fused_rank - h.rank : 0;
  const was = h.fused_rank == null ? "" : delta > 0 ? `<span class="was up" title="was #${h.fused_rank} before re-ranking">▲${delta}</span>`
    : delta < 0 ? `<span class="was down" title="was #${h.fused_rank} before re-ranking">▼${-delta}</span>` : `<span class="was" title="same position">=</span>`;
  return `<article class="src" data-rank="${h.rank}" id="src-${h.rank}"><span class="n">${shownRank}</span>${was}
    <div class="title">${internal ? "" : '<span class="chip">web</span>'}<span>${esc(label)}</span>${part}<span class="score" title="cross-encoder score">${h.score.toFixed(2)}</span></div>
    <p class="text">${highlight(h.text, P.q)}</p>
    ${h.text.length > 260 ? '<button type="button" class="more">Show all</button>' : ""}</article>`;
}

/* The signature moment: sources appear in the order the first-pass search found them, a band of light sweeps over
   them while the cross-encoder reads, then they glide into the order it chose. */
async function rerankReveal(hits, animate) {
  const list = document.getElementById("sources"), state = document.getElementById("rr-state");
  const bind = () => list.querySelectorAll(".more").forEach((b) => b.onclick = () => {
    const c = b.closest(".src"); c.classList.toggle("open"); b.textContent = c.classList.contains("open") ? "Show less" : "Show all"; });
  const finalOrder = [...hits].sort((a, b) => a.rank - b.rank);
  if (!animate || reduced) {
    list.innerHTML = finalOrder.map((h) => srcCard(h, h.rank)).join("");
    list.classList.add("ranked"); state.className = "rr-state done"; state.lastElementChild.textContent = "re-ranked";
    return bind();
  }
  const first = [...hits].sort((a, b) => a.fused_rank - b.fused_rank);
  list.innerHTML = first.map((h) => srcCard(h, "#" + h.fused_rank)).join("");
  bind();
  state.className = "rr-state live"; state.lastElementChild.textContent = "re-ranking…";
  await sleep(450);
  list.classList.add("scanning");
  await sleep(850);
  // FLIP: remember where each card is, reorder, then animate from the old spot to the new one
  const cards = [...list.children], before = new Map(cards.map((c) => [c, c.getBoundingClientRect().top]));
  finalOrder.forEach((h) => list.appendChild(list.querySelector(`[data-rank="${h.rank}"]`)));
  cards.forEach((c) => {
    const dy = before.get(c) - c.getBoundingClientRect().top;
    if (!dy) return;
    c.animate([{ transform: `translateY(${dy}px)` }, { transform: "translateY(0)" }],
      { duration: 700, easing: "cubic-bezier(.2,.8,.2,1)" });
  });
  cards.forEach((c) => { c.querySelector(".n").textContent = c.dataset.rank; });
  list.classList.remove("scanning"); list.classList.add("ranked");
  state.className = "rr-state done"; state.lastElementChild.textContent = "re-ranked";
}

function focusSource(n) {
  const c = document.getElementById(`src-${n}`);
  if (!c) return;
  c.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
  c.classList.remove("flash"); void c.offsetWidth; c.classList.add("flash");
}

/* ================================================================= LIBRARY */
const ext = (d) => (d.filename ? d.filename.split(".").pop().toLowerCase() : "note");

VIEWS.library = async (el) => {
  const cfg = await loadCfg();
  const locked = cfg.auth_required && !apiKey();
  el.innerHTML = `
  <div class="page-head"><div><h1>Library</h1>
    <p>Everything you add here can be searched and quoted on the Ask page. Files are split into overlapping parts, so long documents still give precise answers. Uploading a file with the same name again replaces the old version.</p></div>
    ${cfg.auth_required ? `<div class="keybox">${locked ? `<input class="input" id="key-in" type="password" placeholder="API key to make changes" aria-label="API key" style="width:220px"><button class="btn" id="key-save" type="button">Unlock</button>`
      : `<span class="chip good">${ICON.lock} editing unlocked</span><button class="btn ghost" id="key-clear" type="button">Lock</button>`}</div>` : ""}</div>
  <section class="lib-top">
    <label class="dropzone" id="dz" tabindex="0">
      <input type="file" id="file-in" multiple accept="${(cfg.allowed_types || []).join(",")}" hidden ${locked ? "disabled" : ""}>
      <span class="dz-icon">${ICON.up}</span>
      <h2>${locked ? "Unlock to add documents" : "Drop files to add them"}</h2>
      <p>${locked ? "This server needs an API key for changes." : `or click to choose · up to ${cfg.max_upload_mb} MB each`}</p>
      <div class="types">${(cfg.allowed_types || []).filter((t) => !["markdown", "htm"].includes(t.slice(1))).map((t) => `<span>${t.slice(1).toUpperCase()}</span>`).join("")}</div>
    </label>
    <div class="card lib-side">
      <div class="lib-stats"><div class="stat"><b id="st-docs">–</b><span>documents</span></div><div class="stat"><b id="st-parts">–</b><span>searchable parts</span></div></div>
      <div class="jobs" id="jobs"></div>
      <details id="note-box"><summary class="sub" style="cursor:pointer">Write a short note instead</summary>
        <form class="form" id="note-form"><input class="input" id="note-title" placeholder="Title, e.g. Holiday rota" required maxlength="120">
          <textarea class="textarea" id="note-text" placeholder="The text people should be able to ask about" required></textarea>
          <button class="btn" type="submit" ${locked ? "disabled" : ""}>Save note</button></form></details>
    </div>
  </section>
  <section class="lib-tools"><input class="input" id="doc-filter" placeholder="Filter by name…" value="${esc(P.filter)}" aria-label="Filter documents">
    <span class="sub" id="doc-count"></span></section>
  <section class="docs" id="docs"><div class="skeleton" style="height:150px"></div><div class="skeleton" style="height:150px"></div><div class="skeleton" style="height:150px"></div></section>`;

  const dz = document.getElementById("dz"), fin = document.getElementById("file-in");
  if (!locked) {
    fin.onchange = () => { if (fin.files.length) upload([...fin.files]); fin.value = ""; };
    dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fin.click(); } });
    ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("over"); }));
    ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove("over"); }));
    dz.addEventListener("drop", (e) => { const f = [...(e.dataTransfer?.files || [])]; if (f.length) upload(f); });
  } else {
    dz.addEventListener("click", (e) => { e.preventDefault(); document.getElementById("key-in")?.focus(); });
  }
  document.getElementById("key-save")?.addEventListener("click", () => {
    const v = document.getElementById("key-in").value.trim(); if (!v) return;
    localStorage.setItem("prag-key", v); toast("Editing unlocked on this browser", "good"); VIEWS.library(el);
  });
  document.getElementById("key-clear")?.addEventListener("click", () => { localStorage.removeItem("prag-key"); VIEWS.library(el); });
  document.getElementById("note-form").onsubmit = async (e) => {
    e.preventDefault();
    const title = document.getElementById("note-title").value.trim(), text = document.getElementById("note-text").value.trim();
    try {
      const fd = new FormData();
      fd.append("files", new File([text], `${title}.txt`, { type: "text/plain" }));
      fd.append("title", title);
      const r = await api("/documents", { method: "POST", body: fd });
      track(r.jobs);
      e.target.reset(); document.getElementById("note-box").open = false;
    } catch (err) { toast(err.message, "bad"); }
  };
  document.getElementById("doc-filter").oninput = (e) => { P.filter = e.target.value; paintDocs(); };
  paintJobs();
  await loadDocs();
};

async function loadDocs() {
  try { P.docs = (await api("/documents")).documents; } catch (e) { P.docs = []; toast(e.message, "bad"); }
  paintDocs();
}

function paintDocs() {
  const box = document.getElementById("docs");
  if (!box) return;
  const all = P.docs || [], f = P.filter.toLowerCase();
  const docs = f ? all.filter((d) => `${d.title} ${d.filename || ""} ${d.doc_id}`.toLowerCase().includes(f)) : all;
  document.getElementById("st-docs").textContent = all.length.toLocaleString();
  document.getElementById("st-parts").textContent = all.reduce((a, d) => a + (d.chunks || 1), 0).toLocaleString();
  document.getElementById("doc-count").textContent = f ? `${docs.length} of ${all.length}` : "";
  if (!all.length) {
    box.innerHTML = `<div class="empty" style="grid-column:1/-1">Your library is empty. Drop a PDF, Word file or web page above,
      or <button type="button" class="btn ghost" id="load-demo" style="margin-left:6px">add 5 sample company policies</button></div>`;
    document.getElementById("load-demo").onclick = async (e) => {
      e.target.disabled = true;
      try { await api("/demo/company-docs", { method: "POST" }); toast("Sample policies added", "good"); P.scope = "mine"; await loadDocs(); }
      catch (err) { toast(err.message, "bad"); e.target.disabled = false; }
    };
    return;
  }
  box.innerHTML = docs.map((d, i) => `<button type="button" class="doc" data-id="${esc(d.doc_id)}" style="animation-delay:${Math.min(i * 30, 300)}ms">
    <div class="doc-head"><span class="ftype ${esc(ext(d))}">${esc(ext(d) === "note" ? "TXT" : ext(d))}</span>
      <div><h3>${esc(d.title)}</h3><div class="meta">${d.chunks > 1 ? `${d.chunks} parts · ` : ""}v${d.version} · ${ago(d.updated_at)}</div></div></div>
    <p class="preview">${esc(d.preview)}</p>
    <div class="tags">${d.topic ? `<span class="chip blue">${esc(d.topic)}</span>` : ""}${d.kind === "passage" ? '<span class="chip">passage</span>' : ""}</div></button>`).join("")
    || '<div class="empty" style="grid-column:1/-1">No document matches this filter.</div>';
  box.querySelectorAll(".doc").forEach((b) => { tilt(b, 3); b.onclick = () => openDoc(b.dataset.id); });
}

async function upload(files) {
  const limit = (P.cfg?.max_upload_mb || 25) * 2 ** 20, ok = [];
  for (const f of files) {
    if (f.size > limit) toast(`${f.name} is larger than ${P.cfg.max_upload_mb} MB`, "bad"); else ok.push(f);
  }
  if (!ok.length) return;
  const fd = new FormData(); ok.forEach((f) => fd.append("files", f));
  try { track((await api("/documents", { method: "POST", body: fd })).jobs); }
  catch (e) { toast(e.message, "bad"); }
}

function track(jobs) {
  P.jobs = [...jobs, ...P.jobs].slice(0, 6);
  paintJobs();
  jobs.forEach(async (j) => {
    for (let i = 0; i < 600; i++) {
      await new Promise((r) => setTimeout(r, 600));
      let cur;
      try { cur = await api(`/jobs/${j.id}`); } catch { continue; }
      Object.assign(j, cur); paintJobs();
      if (cur.status === "done") {
        const r = cur.result || {};
        toast(r.status === "unchanged" ? `${j.filename} is unchanged` : `${r.title || j.filename} ${r.status === "updated" ? `updated to v${r.version}` : "added"} · ${r.chunks} part${r.chunks === 1 ? "" : "s"}`, "good");
        P.scope = "mine"; loadDocs(); return;
      }
      if (cur.status === "error") { toast(`${j.filename}: ${cur.error}`, "bad"); return; }
    }
  });
}

function paintJobs() {
  const box = document.getElementById("jobs");
  if (!box) return;
  box.innerHTML = P.jobs.map((j) => {
    const st = j.status === "done" ? (j.result?.status === "unchanged" ? "unchanged" : `${j.result?.chunks} parts · ${Math.round(j.result?.ms || 0)} ms`)
      : j.status === "error" ? esc(j.error || "failed") : j.status === "running" ? "reading and indexing…" : "waiting…";
    return `<div class="job"><span class="name">${esc(j.filename)}</span><span class="state ${j.status}">${st}</span>
      <span class="bar ${j.status}"><i></i></span></div>`;
  }).join("");
}

/* document drawer */
const drawer = document.getElementById("drawer"), panel = document.getElementById("drawer-panel");
function closeDrawer() { drawer.classList.remove("open"); drawer.setAttribute("aria-hidden", "true"); }
drawer.addEventListener("click", (e) => { if (e.target.closest("[data-close]")) closeDrawer(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });

async function openDoc(id) {
  panel.innerHTML = `<div class="loading"><span class="spin"></span>Opening…</div>`;
  drawer.classList.add("open"); drawer.setAttribute("aria-hidden", "false");
  try {
    const d = await api(`/documents/${encodeURIComponent(id)}`);
    const locked = P.cfg?.auth_required && !apiKey();
    panel.innerHTML = `<div class="card-head"><div><h2>${esc(d.title)}</h2>
        <p class="sub">${esc(d.filename || d.doc_id)} · version ${d.version} · ${ago(d.updated_at)} · ${d.chunks.length} part${d.chunks.length === 1 ? "" : "s"}</p></div>
      <button class="icon-btn" type="button" data-close aria-label="Close">${ICON.x}</button></div>
      <div class="btn-row" style="margin-top:16px">
        <button class="btn" type="button" id="doc-ask">Ask about this</button>
        <button class="btn danger" type="button" id="doc-del" ${locked ? "disabled title='Unlock editing first'" : ""}>Delete</button></div>
      ${d.history?.length > 1 ? `<h3 style="margin:22px 0 4px;font-size:13px">History</h3><ul class="timeline">${d.history.slice().reverse().map((h) =>
        `<li class="${esc(h.action)}"><b>v${h.version ?? "–"}</b> ${esc(h.action)} · ${ago(h.at || h.time || h.timestamp)}</li>`).join("")}</ul>` : ""}
      <h3 style="margin:22px 0 0;font-size:13px">What is indexed</h3>
      ${d.chunks.map((c) => `<div class="chunk"><b>PART ${c.chunk + 1}</b>${esc(c.text)}</div>`).join("")}`;
    document.getElementById("doc-ask").onclick = () => { closeDrawer(); P.scope = "mine"; P.last = null; P.q = `What does "${d.title}" say about `; location.hash = "#ask"; };
    document.getElementById("doc-del").onclick = async (e) => {
      if (!confirm(`Delete “${d.title}”? It will no longer be searchable. The change log keeps a record of it.`)) return;
      e.target.disabled = true;
      try { await api(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" }); toast(`Deleted ${d.title}`, "good"); closeDrawer(); loadDocs(); }
      catch (err) { toast(err.message, "bad"); e.target.disabled = false; }
    };
  } catch (e) {
    panel.innerHTML = `<div class="error">${esc(e.message)}</div>`;
  }
}
