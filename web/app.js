/* PrecisionRAG web app: landing page, accounts (sign up, sign in, invitations), and the app (Ask, Library,
   Settings, Account). Plain JS, no build step. Talks only to the /v1 API with a sign-in token kept in this browser. */
"use strict";

const $root = document.getElementById("root");
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const ls = (k, v) => (v === undefined ? localStorage.getItem(k) || "" : v ? localStorage.setItem(k, v) : localStorage.removeItem(k));
const store = {
  get session() { return ls("prag-session"); }, set session(v) { ls("prag-session", v); },
  get wsId() { return ls("prag-ws"); }, set wsId(v) { ls("prag-ws", v); },
  get oldKey() { return ls("prag-key"); }, set oldKey(v) { ls("prag-key", v); },   // from before accounts existed
};
const S = { cfg: null, me: null, ws: null, docs: null, jobs: [], filter: "", chat: [], busy: false, addTab: "files" };
const RANKS = { viewer: 0, editor: 1, admin: 2 };
const can = (role) => (RANKS[S.ws?.role] ?? -1) >= RANKS[role];

const I = {
  ask: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>',
  lib: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 5a2 2 0 0 1 2-2h4l2 2h6a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2z"/></svg>',
  chart: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>',
  thumbUp: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.3a2 2 0 0 0 2-1.7l1.4-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"/></svg>',
  thumbDown: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.7a2 2 0 0 0-2 1.7l-1.4 9a2 2 0 0 0 2 2.3zM17 2h2.7A2.3 2.3 0 0 1 22 4v7a2.3 2.3 0 0 1-2.3 2H17"/></svg>',
  cog: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/></svg>',
  send: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M5 12l7-7 7 7"/></svg>',
  up: '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 15V3M7 8l5-5 5 5"/><path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/></svg>',
  moon: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>',
  out: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9"/></svg>',
  menu: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 7h16M4 12h16M4 17h16"/></svg>',
  x: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6 6 18"/></svg>',
  check: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12l5 5L20 7"/></svg>',
  search: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>',
  doc: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h4"/></svg>',
  quote: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M7 7h4v4c0 3-2 5-4 6M15 7h4v4c0 3-2 5-4 6"/></svg>',
  shield: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6z"/><path d="M9 12l2 2 4-4"/></svg>',
  camera: '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13.5" r="3.5"/></svg>',
  user: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="8" r="4"/><path d="M4 21c1.5-4 4.5-6 8-6s6.5 2 8 6"/></svg>',
  chev: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m7 10 5 5 5-5"/></svg>',
  plus: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>',
  copy: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>',
};

/* ------------------------------------------------------------------ helpers */
const authHeaders = () => ({ ...(store.session ? { Authorization: `Bearer ${store.session}` } : {}),
  ...(store.wsId ? { "X-Workspace": store.wsId } : {}) });
const OFFLINE = "Can't reach the server. Check your connection, then try again.";
let reconnecting = false;
async function api(path, opts = {}) {
  const headers = { ...(opts.body instanceof FormData ? {} : { "Content-Type": "application/json" }), ...authHeaders(), ...(opts.headers || {}) };
  // Reads are safe to repeat: ride out a server restart (502/503/504 or no connection) and short rate limits.
  // Anything that changes data is sent once, so it can never happen twice.
  const safe = !opts.method || opts.method === "GET";
  let r, waited = 0;
  for (let attempt = 0; ; attempt++) {
    try {
      r = await fetch(path, { ...opts, headers });
    } catch {
      r = null;
    }
    const retryable = !r || [502, 503, 504].includes(r.status) || (r.status === 429 && +(r.headers.get("Retry-After") || 99) <= 10);
    if (!safe || !retryable || waited >= 45000) break;
    if (!reconnecting && (!r || r.status !== 429)) { reconnecting = true; toast("Reconnecting to the server…"); }
    const pause = r?.status === 429 ? (+r.headers.get("Retry-After") || 2) * 1000 : Math.min(1000 * 2 ** attempt, 8000);
    await new Promise((res) => setTimeout(res, pause));
    waited += pause;
  }
  if (r && reconnecting) { reconnecting = false; }
  if (!r) throw new Error(OFFLINE);
  const body = await r.json().catch(() => ({}));
  if (r.status === 401 && store.session && !opts.noAuthRedirect) { signOut(body.detail || "Please sign in again."); throw new Error("signed out"); }
  if (!r.ok) {
    const d = body.detail;
    throw new Error(typeof d === "string" ? d : Array.isArray(d) ? d.map((x) => x.msg).join("; ") : `Request failed (${r.status})`);
  }
  return body;
}
const post = (path, data) => api(path, { method: "POST", body: JSON.stringify(data) });
function toast(msg, kind = "") {
  const t = document.createElement("div");
  t.className = `toast ${kind}`; t.textContent = msg;
  document.getElementById("toasts").appendChild(t);
  setTimeout(() => { t.classList.add("out"); setTimeout(() => t.remove(), 320); }, 3800);
}
const ago = (iso) => {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function copy(text, label = "Copied") {
  try { await navigator.clipboard.writeText(text); toast(label, "good"); } catch { toast("Copy failed: select the text and copy it", "bad"); }
}
async function config() { return S.cfg || (S.cfg = await api("/config").catch(() => ({ signup: "open", answers: true, max_upload_mb: 25, allowed_types: [] }))); }

/* ------------------------------------------------------------------ photos */
const photoCache = new Map();          // document id -> object URL of its stored photo
async function photoURL(id) {
  if (!photoCache.has(id)) {
    photoCache.set(id, fetch(`/v1/documents/${encodeURIComponent(id)}/image`, { headers: authHeaders() })
      .then((r) => (r.ok ? r.blob() : null)).then((b) => (b ? URL.createObjectURL(b) : null)).catch(() => null));
  }
  return photoCache.get(id);
}
function forgetPhoto(id) { const p = photoCache.get(id); photoCache.delete(id); p?.then((u) => u && URL.revokeObjectURL(u)); }
/* fill every <img data-photo="id"> below `root` once its photo has loaded */
function loadPhotos(root) {
  root.querySelectorAll("img[data-photo]:not([src])").forEach(async (im) => {
    const u = await photoURL(im.dataset.photo);
    if (u) { im.src = u; im.onload = () => im.classList.add("in"); } else im.remove();
  });
}
const isPhotoFile = (f) => /^image\//.test(f.type) || /\.(jpe?g|png|webp|bmp|tiff?|heic|heif)$/i.test(f.name);
/* a photo chosen for a question: shrink in the browser when it can decode it (HEIC usually not: sent as is) */
async function photoForQuestion(file) {
  const read = (blob) => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(blob); });
  try {
    const bmp = await createImageBitmap(file);
    const scale = (side) => Math.min(1, side / Math.max(bmp.width, bmp.height));
    const draw = (side, q) => { const k = scale(side), c = document.createElement("canvas");
      c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
      c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height); return c.toDataURL("image/jpeg", q); };
    return { send: draw(1600, .85), thumb: draw(360, .7) };
  } catch {
    if (file.size > 9 * 2 ** 20) throw new Error("That photo is too large to attach (over 9 MB).");
    return { send: await read(file), thumb: null };
  }
}

/* ------------------------------------------------------------------ light */
let raf = 0, px = -999, py = -999;
document.addEventListener("pointermove", (e) => {
  px = e.clientX; py = e.clientY;
  if (raf || reduced) return;
  raf = requestAnimationFrame(() => {
    raf = 0;
    const r = document.documentElement.style;
    r.setProperty("--cx", px + "px"); r.setProperty("--cy", py + "px"); r.setProperty("--cl", 1);
    document.querySelectorAll(".rim").forEach((el) => {
      const b = el.getBoundingClientRect();
      if (b.bottom < -200 || b.top > innerHeight + 200) return;
      el.style.setProperty("--x", px - b.left + "px"); el.style.setProperty("--y", py - b.top + "px");
    });
    const lens = document.querySelector(".lens");
    if (lens) {
      const b = lens.getBoundingClientRect(), dx = (px - (b.left + b.width / 2)) / innerWidth, dy = (py - (b.top + b.height / 2)) / innerHeight;
      lens.style.setProperty("--ry", (dx * 16).toFixed(2) + "deg"); lens.style.setProperty("--rx", (8 - dy * 12).toFixed(2) + "deg");
      lens.style.setProperty("--hx", Math.min(80, Math.max(20, 50 + dx * 60)) + "%"); lens.style.setProperty("--hy", Math.min(70, Math.max(15, 35 + dy * 50)) + "%");
    }
  });
}, { passive: true });
addEventListener("scroll", () => document.querySelector(".site-nav")?.classList.toggle("scrolled", scrollY > 10), { passive: true });
document.addEventListener("pointerleave", () => document.documentElement.style.setProperty("--cl", 0));
function revealOnScroll() {
  const els = document.querySelectorAll(".reveal:not(.in)");
  if (!("IntersectionObserver" in window) || reduced) return els.forEach((e) => e.classList.add("in"));
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: .15 });
  els.forEach((e) => io.observe(e));
}
function setTheme(t) { document.documentElement.dataset.theme = t; localStorage.setItem("prag-theme", t); }
const toggleTheme = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");

/* ------------------------------------------------------------------ router */
const APP_PAGES = ["ask", "library", "insights", "settings", "account", "new"];
const routes = { "": landing, signup: () => signupPage(), login: loginPage, start: () => signupPage(), signin: loginPage, join: joinPage,
  forgot: forgotPage, reset: resetPage };
APP_PAGES.forEach((p) => { routes[p] = () => app(p); });
function go(path) { location.hash = "#/" + path; }
async function render() {
  const [path, arg] = location.hash.replace(/^#\/?/, "").split("?")[0].split("/");
  const fn = routes[path] ?? landing;
  if (APP_PAGES.includes(path) && !store.session) return go("login");
  document.getElementById("drawer")?.classList.remove("open");
  await fn(arg);
  revealOnScroll();
}
window.addEventListener("hashchange", render);

/* ================================================================== LANDING */
const logo = (href = "#/") => `<a class="logo" href="${href}"><span class="logo-mark" aria-hidden="true"></span>PrecisionRAG</a>`;

async function landing() {
  document.title = "PrecisionRAG · answers from your company's documents";
  const signedIn = !!store.session;
  $root.innerHTML = `
  <header class="site-nav"><div class="wrap">
    ${logo()}
    <nav class="pill-nav glass" aria-label="Sections"><a href="#how">How it works</a><a href="#trust">Trust</a><a href="#api">API</a></nav>
    <div class="nav-cta">${signedIn ? `<a class="btn" href="#/ask">Open the app</a>`
      : `<a class="btn ghost sm" href="#/login">Sign in</a><a class="btn sm" href="#/signup">Get started</a>`}</div>
  </div></header>

  <section class="hero"><div class="wrap">
    <span class="eyebrow">Retrieval-augmented answers for teams</span>
    <h1>Your company's knowledge, <em>answered with sources.</em></h1>
    <p class="lede">Add your policies, manuals, help pages and notes. Your team asks questions in plain language and gets answers that quote the exact passage. If the answer isn't in your documents, it says so.</p>
    <div class="ctas"><a class="btn lg" href="#/${signedIn ? "ask" : "signup"}">${signedIn ? "Open your workspace" : "Get started free"}</a><a class="btn ghost lg" href="#how">See how it works</a></div>
  </div>
  <div class="hero-stage">
    <div class="lens" aria-hidden="true"><div class="rimlight"></div><div class="body"></div><div class="glint"></div></div>
    <div class="demo glass rim" aria-label="Example question and answer">
      <div class="q">${I.search}<span id="demo-q"></span></div>
      <div class="a" id="demo-a"></div>
      <div class="srcs" id="demo-s"></div>
    </div>
  </div></section>

  <section class="section sky" id="how"><div class="wrap center">
    <span class="eyebrow reveal">How it works</span>
    <h2 class="reveal">Bring your documents. Ask anything about them.</h2>
    <p class="sub reveal">No training, no setup project. Your documents are searched two ways at once and re-read by a precision model before anything is written.</p>
    <div class="cards3">
      <div class="fcard glass rim reveal"><div class="ficon">${I.doc}</div><h3>Add your data</h3>
        <p>Drop in files, paste text, or import a public web page by its address. Long documents are split into overlapping parts so nothing falls between the cracks.</p>
        <div class="formats"><span>PDF</span><span>DOCX</span><span>HTML</span><span>Markdown</span><span>TXT</span><span>Web pages</span></div></div>
      <div class="fcard glass rim reveal"><div class="ficon">${I.quote}</div><h3>Ask in plain language</h3>
        <p>Every answer cites its sources. Click a citation to read the passage it came from, so anyone can check the answer in seconds.</p></div>
      <div class="fcard glass rim reveal"><div class="ficon">${I.shield}</div><h3>Honest when it doesn't know</h3>
        <p>When nothing in your documents is relevant enough, you get "not in your documents" instead of a confident guess, and no AI text is written at all.</p></div>
    </div>
    <ol class="steps" style="padding:0;list-style:none">
      ${[["Read", "Text is pulled out of each file or page."], ["Split", "About 180-word parts that overlap, so context is kept."],
         ["Search", "Meaning-based and keyword search run together."], ["Re-read", "A cross-encoder model re-ranks the best candidates."],
         ["Answer", "Written only from the top passages, with citations."]].map(([h, p], i) =>
        `<li class="step glass rim reveal" style="transition-delay:${i * 70}ms"><b>${String(i + 1).padStart(2, "0")}</b><h4>${h}</h4><p>${p}</p></li>`).join("")}
    </ol>
  </div></section>

  <section class="section" id="trust"><div class="wrap split">
    <div><span class="eyebrow reveal">Trust</span><h2 class="reveal">Your data stays yours.</h2>
      <ul class="ticks">
        ${["Every workspace is isolated: searches, edits and deletes are scoped to your workspace inside the database.",
           "Workspace keys are stored only as a hash. Rotate a key and the old one stops working at once.",
           "Upload a document again and the old version is replaced, so outdated text is never quoted.",
           "Self-host the whole stack with one Docker command, on open-source search and ranking models."].map((t) =>
          `<li class="reveal">${I.check}<span>${t}</span></li>`).join("")}
      </ul></div>
    <div class="glass rim reveal" style="border-radius:28px;padding:28px">
      <span class="eyebrow">When the answer isn't there</span>
      <p style="font-size:20px;font-weight:300;letter-spacing:-.02em;margin:14px 0 18px">"What is our parental leave policy in Brazil?"</p>
      <div class="notfound"><div class="ic">${I.search}</div><div><b>Not in your documents</b><p>The closest passages don't answer this, so no answer was written. Add the right document to your library and ask again.</p></div></div>
    </div>
  </div></section>

  <section class="section sky" id="api"><div class="wrap split">
    <div><span class="eyebrow reveal">API</span><h2 class="reveal">Build it into your own tools.</h2>
      <p class="sub reveal">The same features as the app, over a small HTTP API: upload, import, ask. Use it from a help desk, an intranet or a chat bot.</p>
      <p class="reveal" style="margin-top:22px"><a class="btn ghost" href="/docs" target="_blank" rel="noopener">Read the API reference</a></p></div>
    <div class="codecard glass rim reveal"><div class="bar"><i></i><i></i><i></i></div>
<pre><span class="c"># ask a question in your workspace</span>
curl -X POST ${esc(location.origin)}/v1/ask \\
  -H <span class="s">"X-API-Key: $PRAG_KEY"</span> \\
  -H <span class="s">"Content-Type: application/json"</span> \\
  -d <span class="s">'{"question": "How long do refunds take?"}'</span>

<span class="c"># → { "found": true,
#     "answer": "Refunds are processed within 5 business days [1].",
#     "sources": [ { "n": 1, "title": "Refund policy", ... } ] }</span></pre></div>
  </div></section>

  <section class="final"><div class="wrap">
    <h2 class="reveal" style="font-weight:300;font-size:clamp(34px,5vw,60px);letter-spacing:-.05em;max-width:820px">Give your team answers they can check.</h2>
    <div class="reveal" style="margin-top:30px"><a class="btn lg" href="#/${signedIn ? "ask" : "signup"}">${signedIn ? "Open your workspace" : "Get started free"}</a></div>
  </div></section>
  <footer class="site-foot"><div class="wrap"><span>PrecisionRAG</span><span>Hybrid search · cross-encoder re-ranking · cited answers</span></div></footer>`;
  demoLoop();
}

/* the hero demo types a question, then writes a cited answer, on a loop */
const DEMOS = [
  ["How many days do customers have to return an item?", "Customers can return any item within 30 days of delivery for a full refund [1]. Refunds are processed within 5 business days of the return arriving [1].", ["Refund policy · part 1 of 1"]],
  ["Can I book business class to Singapore?", "Yes, for flights longer than six hours, with director approval [1]. Economy is the default for shorter flights [1].", ["Travel policy · part 2 of 3"]],
  ["Who approves remote work days?", "Your manager. Employees may work remotely 2 days per week with manager approval, logged in the HR portal one week ahead [1].", ["Remote work policy · part 1 of 1", "HR handbook · part 4 of 9"]],
];
let demoRun = 0;
async function demoLoop() {
  const run = ++demoRun, q = document.getElementById("demo-q"), a = document.getElementById("demo-a"), s = document.getElementById("demo-s");
  for (let i = 0; run === demoRun && document.body.contains(q); i = (i + 1) % DEMOS.length) {
    const [qq, aa, src] = DEMOS[i];
    a.innerHTML = ""; s.innerHTML = ""; q.innerHTML = '<i class="caret"></i>';
    for (const ch of qq) { if (run !== demoRun) return; q.innerHTML = esc(q.textContent + ch) + '<i class="caret"></i>'; await sleep(reduced ? 0 : 28); }
    q.textContent = qq; await sleep(500);
    a.innerHTML = '<span class="thinking"><i></i><i></i><i></i></span>'; await sleep(900);
    a.innerHTML = renderAnswer(aa, true);
    s.innerHTML = src.map((x) => `<span class="src-pill">${esc(x)}</span>`).join("");
    await sleep(500); s.querySelectorAll(".src-pill").forEach((p, k) => setTimeout(() => p.classList.add("on"), k * 150));
    await sleep(4200);
  }
}

/* ================================================================== ACCOUNTS */
const authCard = (inner) => `<div class="auth"><div class="auth-card glass rim view-in">${logo()}${inner}</div></div>`;
const pwField = (label = "Password", name = "password", auto = "new-password") =>
  `<label class="field">${label}<span class="pw"><input class="input" type="password" name="${name}" required minlength="${auto === "new-password" ? 8 : 1}" maxlength="200" autocomplete="${auto}"><button type="button" class="icon-btn" data-peek aria-label="Show password">Show</button></span></label>`;
function wirePeek(root) {
  root.querySelectorAll("[data-peek]").forEach((b) => b.onclick = () => {
    const i = b.previousElementSibling; i.type = i.type === "password" ? "text" : "password"; b.textContent = i.type === "password" ? "Show" : "Hide";
  });
}
async function busy(btn, label, fn) {
  const old = btn.innerHTML; btn.disabled = true; btn.innerHTML = `<span class="spin"></span> ${label}`;
  try { return await fn(); } finally { if (document.body.contains(btn)) { btn.disabled = false; btn.innerHTML = old; } }
}
function signedIn(r, landingPage = "ask") {
  store.session = r.token; S.me = { user: r.user, workspaces: r.workspaces };
  const first = r.workspaces.find((w) => w.id === store.wsId) || r.workspaces[0];
  store.wsId = first?.id || ""; S.ws = null;
  go(first ? landingPage : "new");
}

async function signupPage(invite) {
  const cfg = await config();
  if (store.session && !invite) return go("ask");
  const inv = invite ? await api(`/v1/invites/${encodeURIComponent(invite)}`).catch(() => null) : null;
  const claim = !inv && store.oldKey;
  const closed = !inv && !claim && cfg.signup === "closed";
  $root.innerHTML = authCard(`
    <h1>${inv ? `Join ${esc(inv.workspace)}` : "Create your account"}</h1>
    <p>${inv ? `You've been invited as <b>${esc(inv.role)}</b>. Create an account to join.` : claim ? "Your earlier workspace in this browser will be added to your new account." : "Set up a private workspace for your company's documents. You can invite your team next."}</p>
    ${invite && !inv ? `<div class="notice">This invitation link has expired or was withdrawn. Ask for a new one.</div>` : closed ? `<div class="notice">New workspaces are turned off on this server. Ask a workspace admin for an invitation link.</div>` : `
    <form id="f">
      <label class="field">Your name<input class="input" name="name" required maxlength="80" autocomplete="name"></label>
      <label class="field">Work email<input class="input" name="email" type="email" required autocomplete="email"></label>
      ${pwField('Password <span class="hint">at least 8 characters</span>')}
      ${inv || claim ? "" : `<label class="field">Company or team name<input class="input" name="ws" required minlength="2" maxlength="80" placeholder="e.g. Northwind Travel" autocomplete="organization"></label>`}
      ${!inv && !claim && cfg.signup === "token" ? `<label class="field">Invitation code<input class="input" name="code" required autocomplete="off"></label>` : ""}
      <button class="btn lg" type="submit">${inv ? "Create account and join" : "Create account"}</button>
      <span class="hint">Already have an account? <a href="#/login" id="to-login">Sign in</a></span>
    </form>`}`);
  const f = document.getElementById("f");
  if (!f) return;
  wirePeek(f);
  document.getElementById("to-login").onclick = (e) => { if (invite) sessionStorage.setItem("prag-invite", invite); };
  f.elements.name.focus();
  f.onsubmit = (e) => {
    e.preventDefault();
    const v = (n) => f.elements[n]?.value;
    busy(f.querySelector("button[type=submit]"), "Creating…", async () => {
      try {
        const r = await api("/v1/auth/signup", { method: "POST", noAuthRedirect: true, headers: v("code") ? { "X-Signup-Token": v("code") } : {},
          body: JSON.stringify({ name: v("name"), email: v("email"), password: v("password"),
            ...(inv ? { invite } : claim ? { workspace_key: store.oldKey } : { workspace_name: v("ws") }) }) });
        if (claim) store.oldKey = "";
        signedIn(r, inv || claim ? "ask" : "library");
        toast(inv ? `Welcome to ${inv.workspace}` : "Your account is ready", "good");
      } catch (err) { toast(err.message, "bad"); }
    });
  };
}

async function loginPage() {
  if (store.session) return go("ask");
  const cfg = await config();
  $root.innerHTML = authCard(`
    <h1>Welcome back</h1><p>Sign in to your workspaces.</p>
    <form id="f"><label class="field">Email<input class="input" name="email" type="email" required autocomplete="email"></label>
      ${pwField("Password", "password", "current-password")}
      <button class="btn lg" type="submit">Sign in</button>
      <span class="hint">New here? <a href="#/signup">Create an account</a>. ${cfg.password_reset ? `<a href="#/forgot">Forgot your password?</a>` : "Forgot your password? Contact the administrator of this server."}</span></form>`);
  const f = document.getElementById("f");
  wirePeek(f);
  f.elements.email.focus();
  f.onsubmit = (e) => {
    e.preventDefault();
    busy(f.querySelector("button[type=submit]"), "Signing in…", async () => {
      try {
        const r = await api("/v1/auth/login", { method: "POST", noAuthRedirect: true, body: JSON.stringify({ email: f.elements.email.value, password: f.elements.password.value }) });
        const invite = sessionStorage.getItem("prag-invite");
        if (invite) { sessionStorage.removeItem("prag-invite"); store.session = r.token; return go(`join/${invite}`); }
        signedIn(r);
      } catch (err) { toast(err.message, "bad"); f.elements.password.select(); }
    });
  };
}

async function forgotPage() {
  $root.innerHTML = authCard(`<h1>Reset your password</h1><p>Enter your account's email. We'll send a link to choose a new password.</p>
    <form id="f"><label class="field">Email<input class="input" name="email" type="email" required autocomplete="email"></label>
      <button class="btn lg" type="submit">Send reset link</button><span class="hint"><a href="#/login">Back to sign in</a></span></form>`);
  const f = document.getElementById("f");
  f.elements.email.focus();
  f.onsubmit = (e) => {
    e.preventDefault();
    busy(f.querySelector("button"), "Sending…", async () => {
      try {
        const r = await api("/v1/auth/forgot", { method: "POST", noAuthRedirect: true, body: JSON.stringify({ email: f.elements.email.value }) });
        $root.querySelector(".auth-card").innerHTML = `${logo()}<h1>Check your email</h1><p>${esc(r.status)} The link works for one hour.</p><a class="btn" href="#/login">Back to sign in</a>`;
      } catch (err) { toast(err.message, "bad"); }
    });
  };
}

async function resetPage(token) {
  if (!token) return go("forgot");
  $root.innerHTML = authCard(`<h1>Choose a new password</h1><p>You'll be signed out on your other devices.</p>
    <form id="f">${pwField('New password <span class="hint">at least 8 characters</span>')}<button class="btn lg" type="submit">Save and sign in</button></form>`);
  const f = document.getElementById("f");
  wirePeek(f); f.elements.password.focus();
  f.onsubmit = (e) => {
    e.preventDefault();
    busy(f.querySelector("button"), "Saving…", async () => {
      try {
        const r = await api("/v1/auth/reset", { method: "POST", noAuthRedirect: true, body: JSON.stringify({ token, password: f.elements.password.value }) });
        history.replaceState(null, "", location.pathname);       // the token must not stay in the address bar
        signedIn(r); toast("Password changed. You're signed in.", "good");
      } catch (err) { toast(err.message, "bad"); }
    });
  };
}

async function joinPage(invite) {
  if (!invite) return go("");
  if (!store.session) return signupPage(invite);
  let inv;
  try { inv = await api(`/v1/invites/${encodeURIComponent(invite)}`); }
  catch (e) { $root.innerHTML = authCard(`<h1>Invitation not valid</h1><p>${esc(e.message)}</p><a class="btn" href="#/ask">Go to my workspaces</a>`); return; }
  $root.innerHTML = authCard(`<h1>Join ${esc(inv.workspace)}</h1><p>You've been invited as <b>${esc(inv.role)}</b>.</p>
    <button class="btn lg" id="acc" type="button" style="width:100%">Join workspace</button>`);
  document.getElementById("acc").onclick = (e) => busy(e.target, "Joining…", async () => {
    try {
      const r = await post(`/v1/invites/${encodeURIComponent(invite)}/accept`, {});
      store.wsId = r.workspace.id; S.ws = null; S.me = null; go("ask");
      toast(`You joined ${r.workspace.name}`, "good");
    } catch (err) { toast(err.message, "bad"); }
  });
}

function showNewKey(key) {
  $root.innerHTML = authCard(`
    <h1>Your API key</h1>
    <p>Use it to connect other tools (a help desk, an intranet, a chat bot) to <b>${esc(S.ws.name)}</b>. It acts as an admin of this workspace. It is shown <b>only once</b>; only a fingerprint is stored.</p>
    <div class="keybox"><span>${esc(key)}</span><button class="btn soft sm" id="cp" type="button">${I.copy} Copy</button></div>
    <div class="notice" style="margin-top:14px">Keep it secret, like a password. Any earlier key has stopped working.</div>
    <button class="btn lg" id="go" type="button" style="width:100%;margin-top:18px">Back to settings</button>`);
  document.getElementById("cp").onclick = () => copy(key, "Key copied");
  document.getElementById("go").onclick = () => { S.ws = null; app("settings"); };
}

function signOut(msg) {
  const token = store.session;
  store.session = ""; Object.assign(S, { me: null, ws: null, docs: null, jobs: [], chat: [] });
  photoCache.clear();
  if (token && !msg) fetch("/v1/auth/logout", { method: "POST", headers: { Authorization: `Bearer ${token}` } }).catch(() => {});
  if (msg) toast(msg, "bad");
  go("");
}

/* ================================================================== APP SHELL */
async function loadMe() {
  S.me = await api("/v1/me");
  if (!S.me.workspaces.some((w) => w.id === store.wsId)) store.wsId = S.me.workspaces[0]?.id || "";
}
async function app(page) {
  try {
    if (!S.me) await loadMe();
    if (page !== "new" && page !== "account" && !store.wsId) return go("new");
    if (store.wsId && (!S.ws || S.ws.id !== store.wsId)) {
      S.ws = await api("/v1/workspace"); S.docs = null; S.jobs = [];
      S.chat = JSON.parse(localStorage.getItem(`prag-chat-${S.ws.id}`) || "[]");
    }
  } catch (e) {
    if (e.message === "signed out") return;
    if (/not a member|not found/i.test(e.message)) { store.wsId = ""; S.me = null; S.ws = null; return app(page); }
    $root.innerHTML = authCard(`<h1>Can't reach the server</h1><p>${esc(e.message)}</p><button class="btn" type="button" onclick="location.reload()">Try again</button>`);
    return;
  }
  const nav = (id, label, icon, count = "") => `<a class="nav ${page === id ? "on" : ""}" href="#/${id}">${icon}<span>${label}</span>${count !== "" ? `<span class="count">${count}</span>` : ""}</a>`;
  const ws = store.wsId ? S.ws : null, u = S.me.user;
  $root.innerHTML = `<div class="app" id="app">
    <aside class="side"><div class="side-inner glass">
      <div class="ws-name">${logo("#/ask")}
        ${ws ? `<button class="ws-switch" id="wsw" type="button" aria-haspopup="true"><span><b title="${esc(ws.name)}">${esc(ws.name)}</b><span>${esc(ws.role)}</span></span>${I.chev}</button>`
          : `<button class="ws-switch" id="wsw" type="button"><span><b>Your workspaces</b><span>${S.me.workspaces.length}</span></span>${I.chev}</button>`}
        <div class="ws-menu glass" id="wsm" hidden>${S.me.workspaces.map((w) => `<button type="button" data-ws="${esc(w.id)}" class="${w.id === ws?.id ? "on" : ""}"><b>${esc(w.name)}</b><span>${esc(w.role)}</span></button>`).join("")}
          <a href="#/new" class="new">${I.plus} New workspace</a></div></div>
      ${ws ? nav("ask", "Ask", I.ask) + nav("library", "Library", I.lib, ws.documents ?? "") + (ws.role === "admin" ? nav("insights", "Insights", I.chart) : "") + nav("settings", "Settings", I.cog) : ""}
      <div class="side-foot"><a class="who" href="#/account" title="Your account">${I.user}<span><b>${esc(u.name)}</b><span>${esc(u.email)}</span></span></a>
        <button class="icon-btn" id="theme" title="Light / dark" aria-label="Switch light or dark">${I.moon}</button>
        <button class="icon-btn" id="out" title="Sign out" aria-label="Sign out">${I.out}</button></div>
    </div></aside>
    <main class="main"><div class="mobile-top">${logo("#/ask")}<button class="icon-btn" id="menu" aria-label="Menu">${I.menu}</button></div>
      <div id="page" class="view-in" style="display:flex;flex-direction:column;flex:1"></div></main>
  </div>`;
  document.getElementById("theme").onclick = toggleTheme;
  document.getElementById("out").onclick = () => signOut();
  document.getElementById("menu").onclick = () => document.getElementById("app").classList.toggle("menu");
  const sw = document.getElementById("wsw"), menu = document.getElementById("wsm");
  sw.onclick = (e) => { e.stopPropagation(); menu.hidden = !menu.hidden; if (!menu.hidden) document.addEventListener("click", () => { menu.hidden = true; }, { once: true }); };
  menu.querySelectorAll("[data-ws]").forEach((b) => b.onclick = () => {
    store.wsId = b.dataset.ws; S.ws = null;
    const next = page === "new" || page === "account" ? "ask" : page;
    location.hash === `#/${next}` ? app(next) : go(next);
  });
  const el = document.getElementById("page");
  const titles = { ask: "Ask", library: "Library", insights: "Insights", settings: "Settings", account: "Your account", new: "New workspace" };
  document.title = `${titles[page]}${ws ? ` · ${ws.name}` : ""}`;
  await ({ ask: askPage, library: libraryPage, insights: insightsPage, settings: settingsPage, account: accountPage, new: newWorkspacePage })[page](el);
}
async function refreshWs() {
  try { S.ws = await api("/v1/workspace"); const c = document.querySelector('a.nav[href="#/library"] .count'); if (c) c.textContent = S.ws.documents; } catch { /* signed out */ }
}

async function newWorkspacePage(el) {
  const cfg = await config(), first = !S.me.workspaces.length;
  el.innerHTML = `<div class="page-head"><div><span class="eyebrow">Workspaces</span><h1>${first ? "Create your first workspace" : "New workspace"}</h1>
    <p>A workspace holds one company's or team's documents. Members only see the workspaces they belong to.</p></div></div>
    <section class="panel glass rim" style="max-width:560px">${cfg.signup === "closed" ? `<div class="notice">New workspaces are turned off on this server. Ask an admin for an invitation link.</div>` : `
      <form class="stack" id="nw"><label class="field">Company or team name<input class="input" name="name" required minlength="2" maxlength="80" placeholder="e.g. Northwind Travel"></label>
      ${cfg.signup === "token" ? `<label class="field">Invitation code<input class="input" name="code" required autocomplete="off"></label>` : ""}
      <div><button class="btn" type="submit">Create workspace</button></div></form>`}</section>`;
  const f = document.getElementById("nw");
  if (!f) return;
  f.elements.name.focus();
  f.onsubmit = (e) => {
    e.preventDefault();
    busy(f.querySelector("button"), "Creating…", async () => {
      try {
        const r = await api("/v1/workspaces", { method: "POST", body: JSON.stringify({ name: f.elements.name.value }), headers: f.elements.code ? { "X-Signup-Token": f.elements.code.value } : {} });
        store.wsId = r.workspace.id; S.me = null; S.ws = null; go("library"); toast(`${r.workspace.name} is ready. Add your first documents.`, "good");
      } catch (err) { toast(err.message, "bad"); }
    });
  };
}

async function accountPage(el) {
  const u = S.me.user;
  el.innerHTML = `<div class="page-head"><div><span class="eyebrow">Your account</span><h1>${esc(u.name)}</h1><p>${esc(u.email)} · member of ${S.me.workspaces.length} workspace${S.me.workspaces.length === 1 ? "" : "s"}</p></div></div>
  <div class="set-grid">
    <section class="panel glass rim"><h2>Your name</h2>
      <form class="set-row" id="nm" style="margin-top:14px"><label class="field">Name<input class="input" name="name" required maxlength="80" value="${esc(u.name)}"></label><button class="btn" type="submit">Save</button></form></section>
    <section class="panel glass rim"><h2>Password</h2>
      <form class="stack" id="pw" style="margin-top:14px">${pwField("Current password", "current", "current-password")}${pwField('New password <span class="hint">at least 8 characters</span>', "password")}
        <div><button class="btn" type="submit">Change password</button></div><span class="hint">Your other devices will be signed out.</span></form></section>
    <section class="panel glass rim danger-zone"><h2>Delete your account</h2>
      <p class="hint" style="margin:6px 0 14px">Removes you from every workspace. Workspaces you share stay with their other members. This cannot be undone.</p>
      <form class="set-row" id="da">${pwField("Your password", "password", "current-password")}<button class="btn danger" type="submit">Delete my account</button></form></section>
  </div>`;
  wirePeek(el);
  document.getElementById("nm").onsubmit = async (e) => {
    e.preventDefault();
    try { S.me.user = (await api("/v1/me", { method: "PATCH", body: JSON.stringify({ name: e.target.elements.name.value }) })).user; toast("Name saved", "good"); app("account"); }
    catch (err) { toast(err.message, "bad"); }
  };
  document.getElementById("pw").onsubmit = async (e) => {
    e.preventDefault();
    const f = e.target.elements;
    try { await api("/v1/me", { method: "PATCH", body: JSON.stringify({ password: f.password.value, current_password: f.current.value }) }); e.target.reset(); toast("Password changed", "good"); }
    catch (err) { toast(err.message, "bad"); }
  };
  document.getElementById("da").onsubmit = async (e) => {
    e.preventDefault();
    if (!confirm("Delete your account for good?")) return;
    try { await api("/v1/me", { method: "DELETE", body: JSON.stringify({ password: e.target.elements.password.value }) }); store.session = ""; S.me = null; go(""); toast("Your account was deleted", "good"); }
    catch (err) { toast(err.message, "bad"); }
  };
}

/* ================================================================== ASK */
const cleanAnswer = (t) => String(t || "").replace(/(\s*\n\s*(\[\d+\][\s,;]*)+)+\s*$/, "").trim();
const citedIn = (t) => new Set([...String(t || "").matchAll(/\[(\d{1,2})\]/g)].map((m) => +m[1]));
function renderAnswer(text, animate) {
  // A small, safe Markdown subset (the text is escaped first): **bold**, `code`, "* " / "- " / "1. " list lines and
  // "#" headings. Each word is its own span (for the fade-in), so bold and code are tracked word by word.
  let i = 0, bold = false, code = false;
  const words = (line) => line.replace(/[ \t]+\[(\d{1,2})\]/g, "\u2060[$1]").split(/(\s+)/).map((w) => {
    if (!w || /^\s+$/.test(w)) return w;
    let html = "";
    for (const part of w.split(/(\*\*|`)/)) {
      if (part === "**") { bold = !bold; continue; }
      if (part === "`") { code = !code; continue; }
      if (!part) continue;
      let h = part.replace(/\[(\d{1,2})\]/g, '<button type="button" class="cite" data-n="$1" aria-label="Source $1">$1</button>');
      if (code) h = `<code>${h}</code>`;
      if (bold) h = `<b>${h}</b>`;
      html += h;
    }
    if (!html) return "";
    return animate && !reduced ? `<span class="w wd" style="animation-delay:${Math.min(i++ * 22, 1600)}ms">${html}</span>` : `<span class="wd">${html}</span>`;
  }).join("");
  const out = [];
  let list = null;
  const close = () => { if (list) { out.push(`<${list.tag} class="md-list">${list.items.join("")}</${list.tag}>`); list = null; } };
  for (const raw of esc(cleanAnswer(text)).split("\n")) {
    const li = raw.match(/^\s*(?:[*\-•]|(\d{1,2})[.)])\s+(.*)$/);
    if (li) {
      const tag = li[1] ? "ol" : "ul";
      if (!list || list.tag !== tag) { close(); list = { tag, items: [] }; }
      bold = code = false;
      list.items.push(`<li>${words(li[2])}</li>`);
      continue;
    }
    if (!raw.trim() && list) continue;            // a blank line inside a list
    close();
    bold = code = false;
    const h = raw.match(/^\s*#{1,4}\s+(.*)$/);
    out.push(h ? `<b>${words(h[1])}</b>` : words(raw));
    out.push("\n");
  }
  close();
  return out.join("").replace(/\n+$/, "").replace(/\n(?=<[ou]l)/g, "").replace(/(<\/[ou]l>)\n/g, "$1");
}
function saveChat() { localStorage.setItem(`prag-chat-${S.ws.id}`, JSON.stringify(S.chat.slice(-40))); }

// suggested next questions: only under the latest answer, and only questions its documents can answer
function nextHtml(m, idx) {
  if (idx !== S.chat.length - 1) return "";
  if (!m.followUps) return m.waitingNext ? `<div class="next loading" aria-hidden="true"><i></i><i></i><i></i></div>` : `<div class="next"></div>`;
  return `<div class="next">${m.followUps.map((q) => `<button type="button" class="glass rim" data-next="${esc(q)}">${I.send}<span>${esc(q)}</span></button>`).join("")}</div>`;
}
function swapNext(slot) {
  const box = document.querySelector(`.msg-a[data-i="${slot}"] .next`);
  if (box) { box.outerHTML = nextHtml(S.chat[slot], slot); wireNext(); }
}
function wireNext() { document.querySelectorAll("[data-next]").forEach((b) => b.onclick = () => ask(b.dataset.next)); }

function rateHtml(m, idx) {
  if (!m.id || !m.answer) return "";
  if (m.rated) return `<span class="rated">${m.rated === "up" ? "Thanks for the feedback" : "Thanks. Admins will see this answer was not helpful."}</span>`;
  return `<span class="rate"><button class="icon-btn" type="button" data-rate="up" data-i="${idx}" title="Helpful" aria-label="Helpful">${I.thumbUp}</button>
    <button class="icon-btn" type="button" data-rate="down" data-i="${idx}" title="Not helpful" aria-label="Not helpful">${I.thumbDown}</button></span>`;
}
async function rate(idx, up, comment) {
  const m = S.chat[idx];
  try { await post(`/v1/answers/${m.id}/feedback`, { helpful: up, ...(comment ? { comment } : {}) }); m.rated = up ? "up" : "down"; saveChat(); paintThread(false); }
  catch (e) { toast(e.message, "bad"); }
}
function wireRate(th) {
  th.querySelectorAll("[data-rate]").forEach((b) => b.onclick = () => {
    const i = +b.dataset.i;
    if (b.dataset.rate === "up") return rate(i, true);
    const tools = b.closest(".msg-tools");
    tools.querySelector(".rate").outerHTML = `<form class="why" data-i="${i}"><input class="input" name="c" maxlength="1000" placeholder="What was wrong or missing? (optional)" aria-label="What was wrong">
      <button class="btn sm" type="submit">Send</button></form>`;
    const f = tools.querySelector(".why"); f.elements.c.focus();
    f.onsubmit = (e) => { e.preventDefault(); rate(i, false, f.elements.c.value.trim()); };
  });
}

function messageHtml(m, idx, animate) {
  if (m.role === "q") return `<div class="msg-q">${m.thumb ? `<img src="${m.thumb}" alt="Your photo">` : m.photo ? `<span class="chip">${I.camera} photo attached</span>` : ""}${esc(m.text)}</div>`;
  if (m.pending) return `<div class="msg-a"><div class="who"><span class="logo-mark"></span>${S.chat.at(-2)?.photo ? "Looking at your photo and searching your documents" : "Searching your documents"}</div><div class="thinking"><i></i><i></i><i></i></div></div>`;
  if (m.error) return `<div class="msg-a"><div class="error">${esc(m.error)}</div></div>`;
  const asked = m.searchedFor ? `<div class="searched">${I.search}<span>Searched for “${esc(m.searchedFor)}”</span></div>` : "";
  if (m.streaming && (m.found || S.chat[idx - 1]?.photo)) {
    return `<div class="msg-a" data-i="${idx}"><div class="who"><span class="logo-mark"></span>Writing the answer from ${(m.sources || []).length} passages</div>${asked}
      <div class="answer">${renderAnswer(m.answer, false)}<span class="caret"></span></div></div>`;
  }
  const card = (s) => `<div class="src glass rim" data-n="${s.n}" id="s${idx}-${s.n}">
      <div class="top"><span class="n">${s.n}</span>${s.photo ? `<img class="mini" data-photo="${esc(s.document)}" alt="">` : ""}<span class="t">${esc(s.title)}</span><span class="p">${s.photo ? "photo" : s.parts > 1 ? `part ${s.part} of ${s.parts}` : ""}</span></div>
      <div class="body">${s.photo ? `<img class="big" data-photo="${esc(s.document)}" alt="${esc(s.title)}">` : ""}${esc(s.text)}</div></div>`;
  const all = m.sources || [], cited = citedIn(m.answer);
  const used = m.answer && cited.size ? all.filter((s) => cited.has(s.n)) : all, rest = all.filter((s) => !used.includes(s));
  const srcs = used.map(card).join("");
  const more = rest.length ? `<details class="more"><summary>${rest.length} other passage${rest.length === 1 ? "" : "s"} searched</summary><div class="sources">${rest.map(card).join("")}</div></details>` : "";
  const nc = citedIn(m.answer).size || (m.sources || []).length;
  const head = `<div class="who"><span class="logo-mark"></span>${m.found ? `Answered from ${nc} passage${nc === 1 ? "" : "s"}` : "Searched your documents"}${m.ms ? ` · ${(m.ms / 1000).toFixed(1)} s` : ""}</div>${asked}`;
  if (!m.found && m.answer) {        // a photo was attached and nothing in the documents matched
    return `<div class="msg-a" data-i="${idx}">${head}<div class="answer">${renderAnswer(m.answer, animate)}</div>
      <p class="hint" style="margin:10px 0 0">Nothing in your documents matched, so this answer is about your photo only.</p>
      <div class="msg-tools"><button class="btn soft sm" data-copy="${idx}" type="button">${I.copy} Copy</button></div></div>`;
  }
  if (!m.found) {
    return `<div class="msg-a" data-i="${idx}">${head}<div class="notfound"><div class="ic">${I.search}</div><div><b>Not in your documents</b>
      <p>${m.declined ? "The closest passages were read, but none of them answers this." : "Nothing in this workspace answers that closely enough, so no answer was written."} Try rephrasing, or <a href="#/library">add a document</a> that covers it.</p></div></div>
      ${nextHtml(m, idx)}${srcs ? `<div class="sources-label">Closest passages</div><div class="sources">${srcs}</div>` : ""}</div>`;
  }
  const body = m.answer ? `<div class="answer">${renderAnswer(m.answer, animate)}</div>`
    : `<div class="notfound"><div class="ic">${I.search}</div><div><b>Found passages, but no answer was written</b><p>${esc(m.note || "The answer service is not available right now.")} The passages below are what it would have used.</p></div></div>`;
  return `<div class="msg-a" data-i="${idx}">${head}${body}${nextHtml(m, idx)}
    <div class="msg-tools">${m.answer ? `<button class="btn soft sm" data-copy="${idx}" type="button">${I.copy} Copy</button>` : ""}${rateHtml(m, idx)}</div>
    <div class="sources-label">Source${used.length === 1 ? "" : "s"}</div><div class="sources">${srcs}</div>${more}</div>`;
}

async function askPage(el) {
  const docs = S.ws.documents || 0;
  el.innerHTML = `<div class="chat"><div class="thread" id="thread"></div>
    <div class="dock"><div class="attached" id="att" hidden></div>
    <form class="composer glass rim" id="cf">
      <label class="icon-btn attach" title="Ask about a photo" aria-label="Attach a photo">${I.camera}<input type="file" id="cp" accept="image/*" hidden></label>
      <textarea id="cq" rows="1" placeholder="${docs ? "Ask about your documents, or attach a photo…" : "Add documents in the Library first"}" aria-label="Your question"></textarea>
      <button class="send" id="cs" type="submit" aria-label="Ask" disabled>${I.send}</button></form></div>
    <div class="composer-note">Answers come only from ${esc(S.ws.name)}'s documents and cite them.${S.chat.length ? ` <a href="#" id="clear">Clear conversation</a>` : ""}</div></div>`;
  const ta = document.getElementById("cq"), send = document.getElementById("cs");
  const fit = () => { ta.style.height = "auto"; ta.style.height = Math.min(ta.scrollHeight, 180) + "px"; send.disabled = (!ta.value.trim() && !S.attach) || S.busy; };
  const att = document.getElementById("att"), cf = document.getElementById("cf");
  const paintAttach = () => {
    att.hidden = !S.attach;
    att.innerHTML = S.attach ? `${S.attach.thumb ? `<img src="${S.attach.thumb}" alt="">` : `<span class="ph">${I.camera}</span>`}<span>${esc(S.attach.name)}</span>
      <button type="button" class="icon-btn" id="att-x" aria-label="Remove photo">${I.x}</button>` : "";
    document.getElementById("att-x")?.addEventListener("click", () => { S.attach = null; paintAttach(); fit(); });
    fit();
  };
  const attach = async (file) => {
    if (!file || !isPhotoFile(file)) return toast("Only photos can be attached to a question. Add documents in the Library.", "bad");
    try { S.attach = { ...(await photoForQuestion(file)), name: file.name || "pasted photo" }; paintAttach(); ta.focus(); }
    catch (e) { toast(e.message, "bad"); }
  };
  document.getElementById("cp").onchange = (e) => { attach(e.target.files[0]); e.target.value = ""; };
  ta.addEventListener("paste", (e) => { const f = [...(e.clipboardData?.files || [])].find(isPhotoFile); if (f) { e.preventDefault(); attach(f); } });
  ["dragenter", "dragover"].forEach((t) => cf.addEventListener(t, (e) => { e.preventDefault(); cf.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => cf.addEventListener(t, (e) => { e.preventDefault(); cf.classList.remove("over"); }));
  cf.addEventListener("drop", (e) => attach([...(e.dataTransfer?.files || [])][0]));
  ta.addEventListener("input", fit);
  ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (!send.disabled) cf.requestSubmit(); } });
  cf.onsubmit = (e) => {
    e.preventDefault();
    const q = ta.value.trim() || (S.attach ? "What is in this photo, and what do our documents say about it?" : "");
    if (!q) return;
    const photo = S.attach; S.attach = null; ta.value = ""; paintAttach(); ask(q, photo);
  };
  paintAttach();
  document.getElementById("clear")?.addEventListener("click", (e) => { e.preventDefault(); S.chat = []; saveChat(); askPage(el); });
  await paintThread(false);
  ta.focus({ preventScroll: true });
}

async function paintThread(animateLast) {
  const th = document.getElementById("thread");
  if (!th) return;
  if (!S.chat.length) {
    let ideas = [];
    if ((S.ws.documents || 0) > 0) {
      if (!S.docs) S.docs = (await api("/v1/documents").catch(() => ({ documents: [] }))).documents;
      ideas = S.docs.slice(0, 4).map((d) => [`Summarise “${d.title}”`, `What are the key points of ${d.title}?`, d.title]);
    }
    th.innerHTML = `<div class="empty-ask"><span class="logo-mark" style="width:44px;height:44px"></span>
      <h1>${ideas.length ? "What would you like to know?" : "Start by adding your documents"}</h1>
      <p>${ideas.length ? `Ask anything about ${esc(S.ws.name)}'s documents. Every answer links to its sources.` : "Upload files, paste text or import a web page. Then ask questions here."}</p>
      ${ideas.length ? `<div class="suggest">${ideas.map(([label, q, t]) => `<button type="button" class="glass rim" data-q="${esc(q)}">${esc(label)}<small>${esc(t)}</small></button>`).join("")}</div>`
        : `<a class="btn lg" href="#/library" style="margin-top:28px">Add documents</a>`}</div>`;
    th.querySelectorAll("[data-q]").forEach((b) => b.onclick = () => ask(b.dataset.q));
    return;
  }
  th.innerHTML = S.chat.map((m, i) => messageHtml(m, i, animateLast && i === S.chat.length - 1)).join("");
  loadPhotos(th);
  th.querySelectorAll(".cite").forEach((b) => b.onclick = () => {
    const i = b.closest(".msg-a").dataset.i, c = document.getElementById(`s${i}-${b.dataset.n}`);
    if (!c) return;
    const d = c.closest("details"); if (d) d.open = true;
    c.classList.add("open"); c.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
    c.classList.remove("flash"); void c.offsetWidth; c.classList.add("flash");
  });
  th.querySelectorAll(".src").forEach((c) => c.onclick = () => c.classList.toggle("open"));
  wireNext(); wireRate(th);
  th.querySelectorAll("[data-copy]").forEach((b) => b.onclick = () => copy(cleanAnswer(S.chat[+b.dataset.copy].answer), "Answer copied"));
  const last = th.lastElementChild;
  if (last) last.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "end" });
}

// the last few finished turns, so follow-ups ("and for managers?") are understood
function historyFor(slot) {
  const turns = [];
  for (let i = 0; i < slot - 1; i++) {
    const q = S.chat[i], a = S.chat[i + 1];
    if (q.role === "q" && a?.role === "a" && a.answer) turns.push({ q: q.text, a: cleanAnswer(a.answer).slice(0, 3000) });
  }
  return turns.slice(-3);
}

// POST that reads server-sent events: onEvent(name, data) for each one
async function postStream(path, body, onEvent) {
  let r = null;
  for (let wait = 1000; ; wait *= 2) {     // asking changes nothing, so it is safe to retry while the server restarts
    try { r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", ...authHeaders() }, body: JSON.stringify(body) }); } catch { r = null; }
    if ((r && ![502, 503, 504].includes(r.status)) || wait > 16000) break;
    await new Promise((res) => setTimeout(res, wait));
  }
  if (!r) throw new Error(OFFLINE);
  if (!r.ok) {
    const b = await r.json().catch(() => ({}));
    if (r.status === 401 && store.session) { signOut(b.detail || "Please sign in again."); throw new Error("signed out"); }
    throw new Error(typeof b.detail === "string" ? b.detail : r.status === 429 ? "Too many questions at once. Wait a moment and try again." : `Request failed (${r.status})`);
  }
  const reader = r.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let k;
    while ((k = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, k); buf = buf.slice(k + 2);
      const name = (block.match(/^event: (.*)$/m) || [])[1], data = (block.match(/^data: (.*)$/m) || [])[1];
      if (name) onEvent(name, data ? JSON.parse(data) : null);
    }
  }
}

async function ask(q, photo = null) {
  if (S.busy) return;
  S.busy = true;
  S.chat.push({ role: "q", text: q, thumb: photo?.thumb || null, photo: !!photo }, { role: "a", pending: true });
  await paintThread(false);
  const t0 = performance.now(), slot = S.chat.length - 1;
  let text = "", painted = 0, raf = 0;
  const paintText = () => {
    raf = 0;
    const box = document.querySelector(`.msg-a[data-i="${slot}"] .answer`);
    if (box && painted !== text.length) { painted = text.length; box.innerHTML = renderAnswer(text, false) + '<span class="caret"></span>'; }
  };
  try {
    await postStream("/v1/ask/stream", { question: q, history: historyFor(slot), ...(photo ? { image: photo.send } : {}) }, (name, d) => {
      if (name === "sources") {
        S.chat[slot] = { role: "a", streaming: true, found: d.found, sources: d.sources, searchedFor: d.searched_for, answer: "" };
        paintThread(false);
      } else if (name === "token") {
        text += d; if (!raf) raf = requestAnimationFrame(paintText);
      } else if (name === "done") {
        S.chat[slot] = { role: "a", id: d.id, found: d.found, answer: d.answer, sources: d.sources, searchedFor: d.searched_for, declined: d.declined, ms: performance.now() - t0, waitingNext: !!(d.found || d.declined) };
        cancelAnimationFrame(raf); raf = 0; paintThread(false);          // the finished answer now; suggestions follow
      } else if (name === "follow_ups") {
        S.chat[slot] = { ...S.chat[slot], followUps: d, waitingNext: false };
        saveChat(); swapNext(slot);       // also when empty: the loading placeholders must go
      } else if (name === "error") {
        const cur = S.chat[slot];
        S.chat[slot] = !cur.sources ? { role: "a", error: d.detail }                       // the search itself failed
          : { ...cur, streaming: false, answer: text || null, note: d.detail, ms: performance.now() - t0 };   // keep the sources
      }
    });
    if (S.chat[slot].streaming || S.chat[slot].pending) S.chat[slot] = { role: "a", error: "The connection closed before the answer was finished. Try again." };
    else if (S.chat[slot].waitingNext) { S.chat[slot] = { ...S.chat[slot], waitingNext: false, followUps: [] }; swapNext(slot); }   // no suggestions came
  } catch (e) {
    if (e.message === "signed out") return;
    S.chat[slot] = { role: "a", error: e.message };
  } finally { S.busy = false; cancelAnimationFrame(raf); }
  if (S.chat[slot]) delete S.chat[slot].waitingNext;
  saveChat();
  await paintThread(false);
  const ta = document.getElementById("cq"); if (ta) { ta.focus(); document.getElementById("cs").disabled = !ta.value.trim(); }
}

/* ================================================================== LIBRARY */
const kindOf = (d) => (d.photo ? "photo" : d.url ? "web" : d.filename ? d.filename.split(".").pop().toLowerCase() : "text");
async function libraryPage(el) {
  const cfg = await config();
  const short = (list, skip) => (list || []).filter((t) => !skip.includes(t)).map((t) => t.slice(1).toUpperCase());
  const types = short(cfg.document_types || cfg.allowed_types, [".markdown", ".htm"]);
  const ptypes = short(cfg.photo_types, [".jpeg", ".tif", ".heif", ".bmp"]);
  el.innerHTML = `<div class="page-head"><div><span class="eyebrow">Library</span><h1>Your documents</h1>
      <p>Documents and photos here can be searched and quoted on the Ask page. Adding one with the same name again replaces the old version.</p></div></div>
    <div class="lib-grid">
      ${can("editor") ? "" : `<section class="panel glass rim"><h2>Add data</h2><p class="hint" style="margin-top:10px">You can read and ask questions in ${esc(S.ws.name)}. To add or remove documents you need editor rights: ask an admin of this workspace.</p></section>`}
      <section class="panel glass rim" ${can("editor") ? "" : "hidden"}><h2>Add data</h2>
        <div class="seg add-tabs" id="tabs" role="tablist">${[["files", "Files"], ["url", "Web page"], ["text", "Text"]].map(([k, l]) =>
          `<button type="button" role="tab" data-tab="${k}" class="${S.addTab === k ? "on" : ""}">${l}</button>`).join("")}</div>
        <div id="add"></div></section>
      <aside class="panel glass rim"><h2>Overview</h2>
        <div class="stats" style="margin-top:14px"><div class="stat"><b id="st-d">${S.ws.documents ?? "–"}</b><span>documents</span></div><div class="stat"><b id="st-p">${S.ws.parts ?? "–"}</b><span>searchable parts</span></div></div>
        <div class="jobs" id="jobs"></div></aside>
    </div>
    <div class="doc-tools"><h2 style="font-weight:400;font-size:18px;margin:0">All documents</h2><input class="input" id="flt" placeholder="Filter by name…" value="${esc(S.filter)}" aria-label="Filter documents"></div>
    <div class="docs" id="docs"><div class="thinking"><i></i><i></i><i></i></div></div>`;

  const paintAdd = () => {
    const box = document.getElementById("add");
    if (S.addTab === "files") {
      box.innerHTML = `<label class="drop" id="drop" tabindex="0"><input type="file" id="fi" multiple hidden accept="${(cfg.allowed_types || []).join(",")}">
        <span class="ic">${I.up}</span><b>Drop documents or photos here, or click to choose</b><span class="hint">Up to ${cfg.max_upload_mb} MB each · several at once is fine</span>
        <div class="formats">${types.map((t) => `<span>${t}</span>`).join("")}${ptypes.map((t) => `<span class="ph">${t}</span>`).join("")}</div></label>
        <div class="photo-row"><label class="btn ghost sm">${I.camera} Add photos<input type="file" id="fp" accept="image/*" capture="environment" multiple hidden></label>
          <span class="hint">${cfg.photo_descriptions === false ? "Photos are kept with their name and date only (AI descriptions are off)." : "The AI reads each photo, including any text in it, so you can search and ask about it."}</span></div>`;
      const drop = document.getElementById("drop"), fi = document.getElementById("fi");
      fi.onchange = () => { if (fi.files.length) uploadFiles([...fi.files]); fi.value = ""; };
      const fp = document.getElementById("fp");
      fp.onchange = () => { if (fp.files.length) uploadFiles([...fp.files]); fp.value = ""; };
      drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fi.click(); } });
      ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
      ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
      drop.addEventListener("drop", (e) => { const f = [...(e.dataTransfer?.files || [])]; if (f.length) uploadFiles(f); });
    } else if (S.addTab === "url") {
      box.innerHTML = `<form class="stack" id="uf"><label class="field">Page address<input class="input" name="url" type="url" required placeholder="https://www.example.com/help/refunds"></label>
        <label class="field">Title <span class="hint">optional, taken from the page if empty</span><input class="input" name="title" maxlength="200"></label>
        <div><button class="btn" type="submit">Import page</button></div>
        <span class="hint">Public pages, text files and PDFs. Importing the same address again updates it.</span></form>`;
      const f = document.getElementById("uf");
      f.onsubmit = async (e) => {
        e.preventDefault();
        try { track((await post("/v1/documents/url", { url: f.url.value.trim(), title: f.title.value.trim() || null })).jobs); f.reset(); }
        catch (err) { toast(err.message, "bad"); }
      };
    } else {
      box.innerHTML = `<form class="stack" id="tf"><label class="field">Title<input class="input" name="title" required maxlength="200" placeholder="e.g. Holiday rota 2027"></label>
        <label class="field">Text<textarea class="textarea" name="text" required placeholder="Paste a policy, an FAQ, meeting notes…"></textarea></label>
        <div><button class="btn" type="submit">Add text</button></div></form>`;
      const f = document.getElementById("tf");
      if (S.prefill) { f.elements.title.value = S.prefill.title; f.elements.text.focus(); S.prefill = null; }
      f.onsubmit = async (e) => {
        e.preventDefault();
        try { track((await post("/v1/documents/text", { title: f.title.value.trim(), text: f.text.value })).jobs); f.reset(); }
        catch (err) { toast(err.message, "bad"); }
      };
    }
  };
  document.getElementById("tabs").onclick = (e) => {
    const b = e.target.closest("[data-tab]"); if (!b) return;
    S.addTab = b.dataset.tab; document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("on", x === b)); paintAdd();
  };
  document.getElementById("flt").oninput = (e) => { S.filter = e.target.value; paintDocs(); };
  paintAdd(); paintJobs();
  await loadDocs();
}

async function loadDocs() {
  try { S.docs = (await api("/v1/documents")).documents; } catch (e) { if (e.message !== "signed out") toast(e.message, "bad"); S.docs = []; }
  paintDocs();
}

const SAMPLES = [
  ["Refund policy (sample)", "Customers can return any item within 30 days of delivery for a full refund to the original payment method. Refunds are processed within 5 business days after the returned item arrives at our warehouse. Items marked final sale cannot be returned."],
  ["Shipping policy (sample)", "Standard shipping takes 3 to 5 business days and is free on orders over $50. Express shipping takes 1 to 2 business days and costs $15. We do not ship to P.O. boxes."],
  ["Warranty (sample)", "All electronics come with a 1-year limited warranty that covers manufacturing defects. Accidental damage and water damage are not covered. To make a claim, contact support with your order number."],
  ["Remote work policy (sample)", "Employees may work remotely 2 days per week with manager approval. Remote days must be logged in the HR portal one week in advance. Core hours are 10:00 to 15:00 in your local time zone."],
  ["Annual leave policy (sample)", "Full-time employees receive 20 days of paid annual leave per year. Unused leave of up to 5 days can be carried over to the next year. Leave requests need two weeks' notice."],
];

function paintDocs() {
  const box = document.getElementById("docs");
  if (!box) return;
  const all = S.docs || [], f = S.filter.toLowerCase();
  const docs = f ? all.filter((d) => `${d.title} ${d.filename || ""} ${d.url || ""}`.toLowerCase().includes(f)) : all;
  if (!all.length) {
    if (!can("editor")) { box.innerHTML = `<div class="empty"><b>No documents yet</b>An editor or admin of this workspace can add them.</div>`; return; }
    box.innerHTML = `<div class="empty"><b>No documents yet</b>Add files, a web page or some text above.<br>
      <button class="btn ghost sm" id="samples" type="button" style="margin-top:16px">Or try 5 sample company policies</button></div>`;
    document.getElementById("samples").onclick = async (e) => {
      e.target.disabled = true;
      try { const jobs = []; for (const [title, text] of SAMPLES) jobs.push(...(await post("/v1/documents/text", { title, text })).jobs); track(jobs); }
      catch (err) { toast(err.message, "bad"); e.target.disabled = false; }
    };
    return;
  }
  box.innerHTML = docs.map((d, i) => { const k = kindOf(d); return `<button type="button" class="doc glass rim" data-id="${esc(d.id)}" style="animation-delay:${Math.min(i * 25, 300)}ms">
    <span class="ftype ${["pdf", "docx", "web", "text", "photo"].includes(k) ? k : ""}">${k === "photo" ? `<img data-photo="${esc(d.id)}" alt="">${I.camera}` : esc(k === "text" ? "txt" : k)}</span>
    <span style="min-width:0"><span class="t" style="display:block">${esc(d.title)}</span><span class="m" style="display:block">${esc(d.url ? new URL(d.url).hostname : d.filename || "pasted text")} · ${d.photo ? "photo" : `${d.parts} part${d.parts === 1 ? "" : "s"}`}${d.version > 1 ? ` · version ${d.version}` : ""}</span></span>
    <span class="r">${ago(d.updated_at)}</span></button>`; }).join("") || `<div class="empty"><b>No match</b>No document matches “${esc(S.filter)}”.</div>`;
  box.querySelectorAll(".doc").forEach((b) => b.onclick = () => openDoc(b.dataset.id));
  loadPhotos(box);
}

async function uploadFiles(files) {
  const limit = (S.cfg?.max_upload_mb || 25) * 2 ** 20, ok = files.filter((f) => f.size <= limit);
  files.filter((f) => f.size > limit).forEach((f) => toast(`${f.name} is larger than ${S.cfg.max_upload_mb} MB`, "bad"));
  if (!ok.length) return;
  const fd = new FormData(); ok.forEach((f) => fd.append("files", f));
  try { track((await api("/v1/documents", { method: "POST", body: fd })).jobs); } catch (e) { toast(e.message, "bad"); }
}

function track(jobs) {
  S.jobs = [...jobs, ...S.jobs].slice(0, 8); paintJobs();
  let left = jobs.length;
  jobs.forEach(async (j) => {
    for (let n = 0; n < 900; n++) {
      await sleep(700);
      let cur; try { cur = await api(`/v1/jobs/${j.id}`); } catch { continue; }
      Object.assign(j, cur); paintJobs();
      if (cur.status === "done" || cur.status === "error") {
        if (cur.kind === "photo") forgetPhoto(cur.doc);
        if (cur.status === "error") toast(`${j.name}: ${cur.error.replace(/^\w+Error: /, "")}`, "bad");
        else if (jobs.length === 1) toast(cur.result.status === "unchanged" ? `${cur.result.title || j.name} is unchanged` : `${cur.result.title || j.name} ${cur.result.status === "updated" ? `updated to version ${cur.result.version}` : "added"}`, "good");
        if (--left === 0) { if (jobs.length > 1) toast(`${jobs.length} documents processed`, "good"); await refreshWs(); const d = document.getElementById("st-d"); if (d) { d.textContent = S.ws.documents; document.getElementById("st-p").textContent = S.ws.parts; } loadDocs(); }
        return;
      }
    }
  });
}

function paintJobs() {
  const box = document.getElementById("jobs"); if (!box) return;
  box.innerHTML = S.jobs.map((j) => {
    const r = j.result || {};
    const st = j.status === "done" ? (r.status === "unchanged" ? "unchanged" : `${r.photo ? "photo read" : `${r.chunks} part${r.chunks === 1 ? "" : "s"}`} · ${(r.ms / 1000).toFixed(1)} s`)
      : j.status === "error" ? esc((j.error || "failed").replace(/^\w+Error: /, "")) : j.status === "running" ? (j.kind === "photo" ? "looking at the photo…" : "reading…") : "waiting…";
    return `<div class="job"><div class="row"><span class="nm">${esc(r.title || j.name)}</span><span class="st is-${j.status}">${st}</span></div><div class="bar is-${j.status}"><i></i></div></div>`;
  }).join("");
}

/* document drawer */
const drawer = document.getElementById("drawer"), panel = document.getElementById("drawer-panel");
function closeDrawer() { drawer.classList.remove("open"); drawer.setAttribute("aria-hidden", "true"); }
drawer.addEventListener("click", (e) => { if (e.target.closest("[data-close]")) closeDrawer(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });
async function openDoc(id) {
  panel.innerHTML = '<div class="thinking"><i></i><i></i><i></i></div>';
  drawer.classList.add("open"); drawer.setAttribute("aria-hidden", "false");
  try {
    const d = await api(`/v1/documents/${encodeURIComponent(id)}`);
    panel.innerHTML = `<div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-start"><div><span class="eyebrow">${d.photo ? "Photo" : d.url ? "Web page" : d.filename ? "File" : "Text"}</span>
        <h2 style="margin-top:10px">${esc(d.title)}</h2>
        <p class="hint" style="margin:8px 0 0">${d.url ? `<a href="${esc(d.url)}" target="_blank" rel="noopener noreferrer">${esc(d.url)}</a> · ` : d.filename ? esc(d.filename) + " · " : ""}version ${d.version} · updated ${ago(d.updated_at)}</p></div>
        <button class="icon-btn" data-close aria-label="Close">${I.x}</button></div>
      ${d.photo ? `<img class="drawer-photo" data-photo="${esc(id)}" alt="${esc(d.title)}">` : ""}
      <div style="display:flex;gap:8px;margin-top:18px"><button class="btn sm" id="d-ask" type="button">Ask about this</button>${can("editor") && d.url ? `<button class="btn soft sm" id="d-ref" type="button">Refresh from the web</button>` : ""}${can("editor") ? `<button class="btn danger sm" id="d-del" type="button">Delete</button>` : ""}</div>
      ${d.history.length > 1 ? `<div class="sources-label" style="margin-top:24px">History</div><ul class="timeline">${d.history.slice().reverse().map((h) => `<li>${esc(h.action)} · version ${h.version ?? "–"} · ${ago(h.at)}</li>`).join("")}</ul>` : ""}
      <div class="sources-label" style="margin-top:24px">${d.photo ? "What the AI saw in this photo (this is what is searched)" : `What is searchable · ${d.parts.length} part${d.parts.length === 1 ? "" : "s"}`}</div>
      ${d.parts.map((p) => `<div class="part">${d.photo ? "" : `<b>PART ${p.part}</b>`}${esc(p.text)}</div>`).join("")}`;
    loadPhotos(panel);
    document.getElementById("d-ask").onclick = () => { closeDrawer(); go("ask"); setTimeout(() => { const t = document.getElementById("cq"); if (t) { t.value = `According to "${d.title}", `; t.dispatchEvent(new Event("input")); t.focus(); } }, 300); };
    document.getElementById("d-ref")?.addEventListener("click", (e) => busy(e.target, "Fetching…", async () => {
      try {
        let j = (await post(`/v1/documents/${encodeURIComponent(id)}/refresh`, {})).jobs[0];
        while (j.status === "queued" || j.status === "running") { await new Promise((r) => setTimeout(r, 900)); j = await api(`/v1/jobs/${j.id}`); }
        if (j.status === "error") return toast(j.error, "bad");
        toast(j.result?.status === "unchanged" ? "The page has not changed." : `Updated to version ${j.result?.version}.`, "good");
        if (j.result?.status !== "unchanged") { openDoc(id); loadDocs(); }
      } catch (err) { toast(err.message, "bad"); }
    }));
    if (can("editor")) document.getElementById("d-del").onclick = async (e) => {
      if (!confirm(`Delete “${d.title}”? It will no longer be searchable or quoted. This cannot be undone.`)) return;
      e.target.disabled = true;
      try { await api(`/v1/documents/${encodeURIComponent(id)}`, { method: "DELETE" }); forgetPhoto(id); toast(`Deleted ${d.title}`, "good"); closeDrawer(); await refreshWs(); loadDocs(); }
      catch (err) { toast(err.message, "bad"); e.target.disabled = false; }
    };
  } catch (e) { panel.innerHTML = `<div class="error">${esc(e.message)}</div>`; }
}

/* ================================================================== INSIGHTS */
async function insightsPage(el, days = 30) {
  let d;
  try { d = await api(`/v1/insights?days=${days}`); }
  catch (e) { el.innerHTML = `<div class="page-head"><div><h1>Insights</h1><p>${esc(e.message)}</p></div></div>`; return; }
  const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);
  const rated = d.helpful + d.not_helpful;
  const max = Math.max(1, ...d.daily.map((x) => x.questions));
  const stat = (v, label, sub = "") => `<div class="stat glass rim"><b>${v}</b><span>${label}</span>${sub ? `<small>${sub}</small>` : ""}</div>`;
  el.innerHTML = `<div class="page-head"><div><span class="eyebrow">Insights · last ${days} days</span><h1>What people ask</h1>
      <p>Questions asked in ${esc(S.ws.name)}, how often its documents had the answer, and what to add next.</p></div>
      <div class="seg" id="days">${[7, 30, 90].map((n) => `<button type="button" data-d="${n}" class="${n === days ? "on" : ""}">${n} days</button>`).join("")}</div></div>
    <div class="stats">${stat(d.questions, "questions asked", d.people ? `by ${d.people} ${d.people === 1 ? "person" : "people"}` : "")}
      ${stat(pct(d.answer_rate), "answered from your documents", d.questions ? `${d.answered} of ${d.questions}` : "")}
      ${stat(rated ? pct(d.helpful / rated) : "–", "rated helpful", rated ? `${rated} rating${rated === 1 ? "" : "s"}` : "no ratings yet")}
      ${stat(d.median_ms == null ? "–" : `${(d.median_ms / 1000).toFixed(1)} s`, "typical answer time", d.from_cache ? `${d.from_cache} answered instantly from cache` : "")}</div>
    <section class="panel glass rim"><h2>Questions per day</h2>
      <div class="bars" role="img" aria-label="Questions per day">${d.daily.map((x) => `<span style="--h:${(x.questions / max) * 100}%" title="${x.day}: ${x.questions} question${x.questions === 1 ? "" : "s"}"></span>`).join("")}</div>
      <div class="bars-axis"><span>${d.daily[0]?.day || ""}</span><span>today</span></div></section>
    <div class="set-grid two">
      <section class="panel glass rim"><h2>Not answered by your documents</h2>
        <p class="hint" style="margin:6px 0 12px">The most asked first. Adding a document that covers them answers them next time.</p>
        ${d.unanswered.length ? `<div class="qlist">${d.unanswered.map((g) => `<div class="qrow"><span class="q">${esc(g.question)}</span>
          <span class="chip">${g.times}×</span><button class="btn ghost sm" type="button" data-fill="${esc(g.question)}">Add an answer</button></div>`).join("")}</div>`
          : `<p class="hint">Nothing yet: every question found an answer.</p>`}</section>
      <section class="panel glass rim"><h2>Marked not helpful</h2>
        <p class="hint" style="margin:6px 0 12px">Answers people flagged, with what they said was wrong.</p>
        ${d.not_helpful_answers.length ? `<div class="qlist">${d.not_helpful_answers.map((a) => `<div class="qrow col"><span class="q">${esc(a.question)}</span>
          ${a.comment ? `<span class="why-said">“${esc(a.comment)}”</span>` : ""}<small>${ago(new Date(a.at * 1000).toISOString())}</small></div>`).join("")}</div>`
          : `<p class="hint">No answer has been marked as not helpful.</p>`}</section></div>`;
  el.querySelectorAll("[data-d]").forEach((b) => b.onclick = () => insightsPage(el, +b.dataset.d));
  el.querySelectorAll("[data-fill]").forEach((b) => b.onclick = () => {
    S.addTab = "text"; S.prefill = { title: b.dataset.fill.replace(/\?$/, "") }; go("library");
  });
}

/* ================================================================== SETTINGS */
async function settingsPage(el) {
  await refreshWs();
  const ws = S.ws, origin = location.origin, admin = can("admin"), me = S.me.user;
  const [{ members, roles }, invites, keys] = await Promise.all([api("/v1/workspace/members"), admin ? api("/v1/workspace/invites").then((r) => r.invites) : [],
    admin ? api("/v1/workspace/keys").then((r) => r.keys) : []]);
  const roleHelp = { viewer: "reads and asks", editor: "also adds and deletes documents", admin: "also manages members, invitations and the workspace" };
  el.innerHTML = `<div class="page-head"><div><span class="eyebrow">Settings</span><h1>${esc(ws.name)}</h1><p>Created ${ago(ws.created_at)} · ${ws.documents} documents · ${members.length} member${members.length === 1 ? "" : "s"} · you are ${esc(ws.role)}</p></div></div>
  <div class="set-grid">
    <section class="panel glass rim"><h2>Members</h2>
      <div class="members">${members.map((m) => `<div class="member"><span class="av">${esc((m.name || "?")[0].toUpperCase())}</span>
        <span class="who2"><b>${esc(m.name)}${m.id === me.id ? " (you)" : ""}</b><span>${esc(m.email)}</span></span>
        ${admin ? `<select class="input role" data-uid="${esc(m.id)}" aria-label="Role of ${esc(m.name)}">${roles.map((r) => `<option value="${r}" ${r === m.role ? "selected" : ""}>${r}</option>`).join("")}</select>
          <button class="icon-btn" data-rm="${esc(m.id)}" title="Remove from workspace" aria-label="Remove ${esc(m.name)}">${I.x}</button>`
        : `<span class="chip">${esc(m.role)}</span>`}</div>`).join("") || `<p class="hint">No people yet: this workspace is used through its API key.</p>`}</div>
      <p class="hint" style="margin-top:12px">${roles.map((r) => `<b>${r}</b> ${roleHelp[r]}`).join(" · ")}</p></section>
    ${admin ? `<section class="panel glass rim"><h2>Invite people</h2>
      <p class="hint" style="margin:6px 0 14px">Create a link and send it to your colleagues by email or chat. Anyone with the link can join with the role you pick, until it expires or you withdraw it.</p>
      <form class="set-row" id="inv"><label class="field">Role<select class="input" name="role">${roles.map((r) => `<option value="${r}" ${r === "editor" ? "selected" : ""}>${r}</option>`).join("")}</select></label>
        <label class="field">Valid for<select class="input" name="days"><option value="1">1 day</option><option value="7" selected>7 days</option><option value="30">30 days</option></select></label>
        <button class="btn" type="submit">Create invitation link</button></form>
      <div id="newlink"></div>
      ${invites.length ? `<div class="sources-label" style="margin-top:18px">Active links</div><div class="members">${invites.map((i) => `<div class="member"><span class="chip">${esc(i.role)}</span>
        <span class="who2"><b>Created ${ago(i.created_at)}</b><span>expires ${new Date(i.expires_at).toLocaleDateString()} · used ${i.uses} time${i.uses === 1 ? "" : "s"}</span></span>
        <button class="btn ghost sm" data-revoke="${esc(i.id)}" type="button">Withdraw</button></div>`).join("")}</div>` : ""}</section>
    <section class="panel glass rim"><h2>Workspace name</h2>
      <form class="set-row" id="rn" style="margin-top:14px"><label class="field">Name<input class="input" name="name" required minlength="2" maxlength="80" value="${esc(ws.name)}"></label><button class="btn" type="submit">Save</button></form></section>
    <section class="panel glass rim"><h2>API keys and website chat</h2>
      <p class="hint" style="margin:6px 0 14px">Connect other tools, or add a chat box to your website. Keys go in the <code>X-API-Key</code> header; only a fingerprint is stored. Reference: <a href="/docs" target="_blank" rel="noopener">${esc(origin)}/docs</a></p>
      <div class="members">
        <div class="member"><span class="chip">admin</span><span class="who2"><b>Main key</b><span>${esc(ws.key_hint)}</span></span><button class="btn ghost sm" id="rot" type="button">Replace</button></div>
        ${keys.map((k) => `<div class="member"><span class="chip">${esc(k.role)}</span><span class="who2"><b>${esc(k.name)}</b>
          <span>${esc(k.key_hint)}${k.origins.length ? ` · website: ${esc(k.origins.join(", "))}` : ""} · ${k.last_used_at ? `used ${ago(k.last_used_at)}` : "never used"}</span></span>
          <button class="btn ghost sm" data-revoke-key="${esc(k.id)}" type="button">Revoke</button></div>`).join("")}</div>
      <form class="stack" id="nk" style="margin-top:16px">
        <div class="set-row"><label class="field">Name<input class="input" name="name" required maxlength="60" placeholder="e.g. Help desk bot"></label>
          <label class="field">Can<select class="input" name="role"><option value="viewer">ask and read (viewer)</option><option value="editor">also add and delete documents (editor)</option><option value="admin">do everything (admin)</option></select></label></div>
        <label class="field">For a website chat box <span class="hint">optional: your site's address, e.g. https://www.example.com (several separated by spaces). Only viewer keys can be used on websites.</span>
          <input class="input" name="origins" placeholder="https://www.example.com" autocomplete="off"></label>
        <div><button class="btn" type="submit">Create key</button></div></form>
      <div id="newkey"></div>
<pre class="snippet"># ask
curl -X POST ${esc(origin)}/v1/ask -H "X-API-Key: $PRAG_KEY" \\
     -H "Content-Type: application/json" -d '{"question": "How long do refunds take?"}'

# upload a file or a photo
curl -X POST ${esc(origin)}/v1/documents -H "X-API-Key: $PRAG_KEY" -F "files=@handbook.pdf"</pre></section>
    <section class="panel glass rim danger-zone"><h2>Delete workspace</h2>
      <p class="hint" style="margin:6px 0 14px">Deletes every document and photo, all members' access, invitation links and the API key. This cannot be undone.</p>
      <form class="set-row" id="del"><label class="field"><span>Type <b>${esc(ws.name)}</b> to confirm</span><input class="input" name="confirm" autocomplete="off"></label><button class="btn danger" type="submit">Delete workspace</button></form></section>`
    : `<section class="panel glass rim"><h2>Leave workspace</h2>
      <p class="hint" style="margin:6px 0 14px">You will lose access to ${esc(ws.name)} until someone invites you again.</p>
      <button class="btn danger" id="leave" type="button">Leave ${esc(ws.name)}</button></section>`}
  </div>`;
  const reload = (wsGone = false) => { S.me = null; S.ws = null; if (wsGone) store.wsId = ""; app(wsGone ? "ask" : "settings"); };
  el.querySelectorAll("select.role").forEach((sel) => sel.onchange = async () => {
    try { await api(`/v1/workspace/members/${sel.dataset.uid}`, { method: "PATCH", body: JSON.stringify({ role: sel.value }) }); toast("Role changed", "good"); }
    catch (err) { toast(err.message, "bad"); }
    reload();
  });
  el.querySelectorAll("[data-rm]").forEach((b) => b.onclick = async () => {
    const self = b.dataset.rm === me.id;
    if (!confirm(self ? `Leave ${ws.name}?` : "Remove this person from the workspace?")) return;
    try { await api(`/v1/workspace/members/${b.dataset.rm}`, { method: "DELETE" }); toast(self ? "You left the workspace" : "Removed", "good"); reload(self); }
    catch (err) { toast(err.message, "bad"); }
  });
  document.getElementById("leave")?.addEventListener("click", async () => {
    if (!confirm(`Leave ${ws.name}?`)) return;
    try { await api(`/v1/workspace/members/${me.id}`, { method: "DELETE" }); toast("You left the workspace", "good"); reload(true); }
    catch (err) { toast(err.message, "bad"); }
  });
  if (!admin) return;
  document.getElementById("inv").onsubmit = async (e) => {
    e.preventDefault();
    try {
      const r = await post("/v1/workspace/invites", { role: e.target.elements.role.value, days: +e.target.elements.days.value });
      const link = `${location.origin}${location.pathname}#/join/${r.token}`;
      document.getElementById("newlink").innerHTML = `<div class="keybox" style="margin-top:14px"><span>${esc(link)}</span><button class="btn soft sm" id="cpl" type="button">${I.copy} Copy link</button></div>
        <p class="hint" style="margin-top:8px">This link is shown once. Send it to the people you want to invite.</p>`;
      document.getElementById("cpl").onclick = () => copy(link, "Invitation link copied");
    } catch (err) { toast(err.message, "bad"); }
  };
  el.querySelectorAll("[data-revoke]").forEach((b) => b.onclick = async () => {
    try { await api(`/v1/workspace/invites/${b.dataset.revoke}`, { method: "DELETE" }); toast("Link withdrawn", "good"); reload(); } catch (err) { toast(err.message, "bad"); }
  });
  document.getElementById("rn").onsubmit = async (e) => {
    e.preventDefault();
    try { await api("/v1/workspace", { method: "PATCH", body: JSON.stringify({ name: e.target.elements.name.value }) }); toast("Name saved", "good"); reload(); }
    catch (err) { toast(err.message, "bad"); }
  };
  const nk = document.getElementById("nk");
  nk.elements.origins.oninput = () => { if (nk.elements.origins.value.trim()) nk.elements.role.value = "viewer"; };
  nk.onsubmit = async (e) => {
    e.preventDefault();
    const f = nk.elements, origins = f.origins.value.split(/[\s,]+/).filter(Boolean);
    try {
      const r = await post("/v1/workspace/keys", { name: f.name.value, role: f.role.value, origins });
      const snippet = `<script src="${location.origin}/ui/widget.js" data-key="${r.api_key}" async></script>`;
      document.getElementById("newkey").innerHTML = `<div class="notice" style="margin-top:14px">Copy the key now: it is shown only once.</div>
        <div class="keybox" style="margin-top:10px"><span>${esc(r.api_key)}</span><button class="btn soft sm" id="cpk" type="button">${I.copy} Copy key</button></div>
        ${origins.length ? `<p class="hint" style="margin:12px 0 6px">Paste this just before <code>&lt;/body&gt;</code> on ${esc(origins.join(", "))}:</p>
        <div class="keybox"><span>${esc(snippet)}</span><button class="btn soft sm" id="cps" type="button">${I.copy} Copy</button></div>` : ""}
        <button class="btn ghost sm" id="kdone" type="button" style="margin-top:10px">Done</button>`;
      document.getElementById("cpk").onclick = () => copy(r.api_key, "Key copied");
      document.getElementById("cps")?.addEventListener("click", () => copy(snippet, "Snippet copied"));
      document.getElementById("kdone").onclick = () => reload();
      nk.reset();
    } catch (err) { toast(err.message, "bad"); }
  };
  el.querySelectorAll("[data-revoke-key]").forEach((b) => b.onclick = async () => {
    if (!confirm("Revoke this key? Anything using it stops working straight away.")) return;
    try { await api(`/v1/workspace/keys/${b.dataset.revokeKey}`, { method: "DELETE" }); toast("Key revoked", "good"); reload(); } catch (err) { toast(err.message, "bad"); }
  });
  document.getElementById("rot").onclick = async () => {
    if (!confirm("Replace the main key? Anything using the current main key stops working straight away. Other keys keep working.")) return;
    try { const r = await post("/v1/workspace/key", {}); showNewKey(r.api_key); } catch (err) { toast(err.message, "bad"); }
  };
  document.getElementById("del").onsubmit = async (e) => {
    e.preventDefault();
    if (e.target.elements.confirm.value.trim() !== ws.name) return toast("Type the workspace name exactly to confirm.", "bad");
    try { await api("/v1/workspace", { method: "DELETE" }); localStorage.removeItem(`prag-chat-${ws.id}`); toast("Workspace deleted", "good"); reload(true); }
    catch (err) { toast(err.message, "bad"); }
  };
}

render();
