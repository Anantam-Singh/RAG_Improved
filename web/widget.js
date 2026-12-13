/* PrecisionRAG website chat widget. Add to any page:

   <script src="https://YOUR-SERVER/ui/widget.js" data-key="prag_…" async></script>

   Optional attributes: data-title="Ask Northwind", data-greeting="Hi! Ask me about our policies.",
   data-color="#5b5bd6", data-position="left".
   Use a viewer key limited to your website (Settings → API keys → "For a website"): it is visible in the page source,
   so it can only ask questions, and only from your site. Everything lives in a shadow DOM: no style leaks either way. */
(() => {
  const me = document.currentScript || [...document.scripts].find((s) => /widget\.js/.test(s.src));
  if (!me || window.__pragWidget) return;
  window.__pragWidget = true;
  const KEY = me.dataset.key, BASE = new URL(me.src).origin;
  const COLOR = /^#[0-9a-f]{3,8}$/i.test(me.dataset.color || "") ? me.dataset.color : "#5b5bd6";
  const LEFT = me.dataset.position === "left";
  if (!KEY) { console.warn("PrecisionRAG widget: data-key is missing"); return; }
  const store = sessionStorage, SK = "prag-widget-" + KEY.slice(-8);
  let chat = JSON.parse(store.getItem(SK) || "[]"), busy = false, title = me.dataset.title || "Ask us";
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const save = () => store.setItem(SK, JSON.stringify(chat.slice(-20)));

  const host = document.createElement("div");
  host.style.cssText = "position:fixed;z-index:2147483000;bottom:0;" + (LEFT ? "left:0" : "right:0");
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `<style>
    :host { all: initial; }
    * { box-sizing: border-box; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
    .fab { position: fixed; bottom: 20px; ${LEFT ? "left" : "right"}: 20px; width: 56px; height: 56px; border-radius: 50%; border: 0; cursor: pointer;
      background: ${COLOR}; color: #fff; box-shadow: 0 10px 30px -8px rgba(20,20,40,.45); display: grid; place-items: center; transition: transform .2s; }
    .fab:hover { transform: scale(1.06); } .fab:focus-visible, button:focus-visible, textarea:focus-visible { outline: 2px solid ${COLOR}; outline-offset: 2px; }
    .panel { position: fixed; bottom: 88px; ${LEFT ? "left" : "right"}: 20px; width: min(390px, calc(100vw - 24px)); height: min(600px, calc(100vh - 110px));
      background: #fbfbfd; color: #17181c; border-radius: 22px; box-shadow: 0 24px 70px -18px rgba(20,20,50,.45), 0 0 0 1px rgba(20,20,40,.06);
      display: flex; flex-direction: column; overflow: hidden; transform-origin: bottom ${LEFT ? "left" : "right"}; animation: pop .22s ease-out; }
    .panel[hidden] { display: none; }
    @keyframes pop { from { opacity: 0; transform: scale(.96) translateY(8px); } }
    @media (max-width: 520px) { .panel { inset: 0; width: 100vw; height: 100dvh; border-radius: 0; bottom: 0; } }
    @media (prefers-reduced-motion: reduce) { .panel, .fab { animation: none; transition: none; } }
    header { display: flex; align-items: center; gap: 10px; padding: 16px 16px 14px; border-bottom: 1px solid rgba(20,20,40,.07); }
    header .dot { width: 26px; height: 26px; border-radius: 50%; background: radial-gradient(circle at 30% 30%, #fff 0 18%, ${COLOR} 60%); flex: none; }
    header b { font-size: 15px; font-weight: 600; flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .x { border: 0; background: none; cursor: pointer; width: 32px; height: 32px; border-radius: 8px; color: #555; font-size: 20px; line-height: 1; }
    .x:hover { background: rgba(20,20,40,.06); }
    .log { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 14px; font-size: 14.5px; line-height: 1.5; }
    .q { align-self: flex-end; background: #17181c; color: #fff; padding: 9px 13px; border-radius: 16px 16px 4px 16px; max-width: 85%; white-space: pre-wrap; }
    .a { align-self: flex-start; max-width: 100%; }
    .a .txt { white-space: pre-wrap; }
    .hello { color: #555; }
    .cite { display: inline-grid; place-items: center; min-width: 18px; height: 18px; padding: 0 4px; margin-left: 2px; border-radius: 6px; border: 0;
      background: ${COLOR}22; color: ${COLOR}; font-size: 11px; font-weight: 600; cursor: pointer; vertical-align: 1px; }
    .srcs { margin-top: 8px; display: flex; flex-direction: column; gap: 6px; }
    .src { border: 1px solid rgba(20,20,40,.08); border-radius: 12px; padding: 8px 10px; font-size: 12.5px; background: #fff; }
    .src b { font-weight: 600; } .src p { margin: 4px 0 0; color: #444; display: none; white-space: pre-wrap; } .src.open p { display: block; }
    .src button { all: unset; cursor: pointer; display: block; width: 100%; }
    .none { color: #555; background: rgba(20,20,40,.04); border-radius: 12px; padding: 10px 12px; }
    .next { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
    .next button { border: 1px solid ${COLOR}44; background: #fff; color: #17181c; border-radius: 999px; padding: 6px 11px; font-size: 12.5px; cursor: pointer; text-align: left; }
    .next button:hover { background: ${COLOR}12; }
    .dots i { display: inline-block; width: 6px; height: 6px; margin-right: 4px; border-radius: 50%; background: #999; animation: b 1s infinite; }
    .dots i:nth-child(2) { animation-delay: .15s; } .dots i:nth-child(3) { animation-delay: .3s; }
    @keyframes b { 50% { opacity: .3; } }
    form { display: flex; gap: 8px; padding: 12px; border-top: 1px solid rgba(20,20,40,.07); background: #fff; }
    textarea { flex: 1; resize: none; border: 1px solid rgba(20,20,40,.12); border-radius: 14px; padding: 10px 12px; font-size: 14.5px; max-height: 110px; color: #17181c; background: #fff; overflow-y: hidden; line-height: 1.4; }
    .send { border: 0; border-radius: 14px; width: 44px; background: ${COLOR}; color: #fff; cursor: pointer; font-size: 18px; }
    .send:disabled { opacity: .45; cursor: default; }
    footer { text-align: center; font-size: 11px; color: #888; padding: 0 0 10px; background: #fff; }
  </style>
  <button class="fab" part="button" aria-label="Open chat" aria-expanded="false">
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg></button>
  <div class="panel" role="dialog" aria-label="Chat" hidden>
    <header><span class="dot"></span><b id="t"></b><button class="x" type="button" aria-label="Close">×</button></header>
    <div class="log" id="log" aria-live="polite"></div>
    <form id="f"><textarea id="in" rows="1" placeholder="Type your question…" aria-label="Your question" maxlength="2000"></textarea>
      <button class="send" type="submit" aria-label="Send" disabled>↑</button></form>
    <footer>Answers come from our documents and show their sources.</footer>
  </div>`;
  document.body.appendChild(host);
  const $ = (s) => root.querySelector(s);
  const fab = $(".fab"), panel = $(".panel"), log = $("#log"), input = $("#in"), send = $(".send");
  $("#t").textContent = title;

  const answerHtml = (text, i) => esc(text).replace(/\[(\d{1,2})\]/g, `<button class="cite" type="button" data-m="${i}" data-n="$1">$1</button>`);
  function render() {
    const hello = me.dataset.greeting || "Hi! Ask me anything about our documents.";
    log.innerHTML = `<div class="a hello">${esc(hello)}</div>` + chat.map((m, i) => {
      if (m.q) return `<div class="q">${esc(m.q)}</div>`;
      if (m.pending) return `<div class="a dots" aria-label="Searching"><i></i><i></i><i></i></div>`;
      if (m.error) return `<div class="a none">${esc(m.error)}</div>`;
      if (!m.answer && !m.streaming) return `<div class="a"><div class="none">I couldn't find that in our documents. Try asking another way.</div>${nextHtml(m, i)}</div>`;
      const cited = new Set([...(m.answer || "").matchAll(/\[(\d{1,2})\]/g)].map((x) => +x[1]));
      const srcs = (m.sources || []).filter((s) => cited.has(s.n));
      return `<div class="a"><div class="txt">${answerHtml(m.answer || "", i)}</div>
        ${srcs.length ? `<div class="srcs">${srcs.map((s) => `<div class="src" id="s${i}-${s.n}"><button type="button"><b>${s.n} · ${esc(s.title)}</b><p>${esc(s.text)}</p></button></div>`).join("")}</div>` : ""}
        ${nextHtml(m, i)}</div>`;
    }).join("");
    log.querySelectorAll(".src button").forEach((b) => b.onclick = () => b.parentElement.classList.toggle("open"));
    log.querySelectorAll(".cite").forEach((b) => b.onclick = () => { const s = root.getElementById(`s${b.dataset.m}-${b.dataset.n}`); if (s) { s.classList.add("open"); s.scrollIntoView({ block: "nearest" }); } });
    log.querySelectorAll("[data-next]").forEach((b) => b.onclick = () => ask(b.dataset.next));
    log.scrollTop = log.scrollHeight;
  }
  const nextHtml = (m, i) => (i === chat.length - 1 && m.followUps?.length ? `<div class="next">${m.followUps.map((q) => `<button type="button" data-next="${esc(q)}">${esc(q)}</button>`).join("")}</div>` : "");

  async function ask(q) {
    if (busy || !q.trim()) return;
    busy = true; send.disabled = true;
    const history = [];
    for (let i = 0; i + 1 < chat.length; i++) if (chat[i].q && chat[i + 1].answer) history.push({ q: chat[i].q, a: chat[i + 1].answer.slice(0, 2000) });
    chat.push({ q }, { pending: true }); render();
    const slot = chat.length - 1;
    try {
      const r = await fetch(BASE + "/v1/ask/stream", { method: "POST", headers: { "Content-Type": "application/json", "X-API-Key": KEY },
        body: JSON.stringify({ question: q, history: history.slice(-3) }) });
      if (!r.ok) { const b = await r.json().catch(() => ({})); throw new Error(r.status === 429 ? "Too many questions right now. Please wait a moment." : b.detail || "Something went wrong."); }
      const reader = r.body.getReader(), dec = new TextDecoder();
      let buf = "", text = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let k;
        while ((k = buf.indexOf("\n\n")) >= 0) {
          const block = buf.slice(0, k); buf = buf.slice(k + 2);
          const ev = (block.match(/^event: (.*)$/m) || [])[1], data = JSON.parse((block.match(/^data: (.*)$/m) || [])[1] || "null");
          if (ev === "sources") chat[slot] = { streaming: true, sources: data.sources, answer: "" };
          else if (ev === "token") { text += data; chat[slot].answer = text; }
          else if (ev === "done") chat[slot] = { answer: data.answer, sources: data.sources };
          else if (ev === "follow_ups") chat[slot].followUps = data;
          else if (ev === "error") chat[slot] = { error: data.detail };
          render();
        }
      }
      if (chat[slot].pending || chat[slot].streaming) chat[slot] = { error: "The connection closed early. Please try again." };
    } catch (e) { chat[slot] = { error: e.message }; }
    busy = false; save(); render(); fit(); input.focus();
  }

  const fit = () => {
    input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 110) + "px";
    input.style.overflowY = input.scrollHeight > 110 ? "auto" : "hidden"; send.disabled = busy || !input.value.trim();
  };
  const open = (on) => {
    panel.hidden = !on; fab.setAttribute("aria-expanded", String(on));
    if (on) { render(); input.focus(); }
  };
  fab.onclick = () => open(panel.hidden);
  $(".x").onclick = () => { open(false); fab.focus(); };
  root.addEventListener("keydown", (e) => { if (e.key === "Escape" && !panel.hidden) { open(false); fab.focus(); } });
  input.addEventListener("input", fit);
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#f").requestSubmit(); } });
  $("#f").onsubmit = (e) => { e.preventDefault(); const q = input.value; input.value = ""; fit(); ask(q); };
  if (!me.dataset.title) fetch(BASE + "/v1/widget", { headers: { "X-API-Key": KEY } }).then((r) => (r.ok ? r.json() : null))
    .then((d) => { if (d?.name) $("#t").textContent = title = `Ask ${d.name}`; }).catch(() => {});
})();
