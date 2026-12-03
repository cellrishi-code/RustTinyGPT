/* RustTinyGPT frontend
 * Backend contract (unchanged):
 *   GET  /api/health        -> { model_loaded }
 *   GET  /api/model         -> { num_layers, num_heads, embed_dim, ffn_dim, vocab_size,
 *                                parameter_count, context_length, dataset_name, tokenizer }
 *   GET  /api/training-log  -> { entries: [{ iter, train_loss, val_loss }] }
 *   POST /api/generate      -> body { prompt, max_tokens, temperature, top_k, greedy }
 *                              resp { prompt, generated_text, generated_tokens }
 */
(() => {
  "use strict";

  const API_BASE = "";
  const KEY_CONVS = "rtg.v1.conversations";
  const KEY_SETTINGS = "rtg.v1.settings";
  const KEY_SIDEBAR = "rtg.v1.sidebar";
  const MAX_CONVS = 50;
  const STARTERS = ["First Citizen:\n", "The king was ", "ROMEO:\n", "What is the "];
  const DEFAULTS = { temperature: 0.8, maxTokens: 120, topK: 10, greedy: false };

  const $ = (id) => document.getElementById(id);
  const el = {
    app: $("app"), sidebar: $("sidebar"), scrim: $("scrim"),
    historyList: $("history-list"), newChat: $("new-chat"),
    collapse: $("sidebar-collapse"), openSidebar: $("sidebar-open"),
    statusBtn: $("status-btn"), statusDot: $("status-dot"), statusText: $("status-text"),
    openSettings: $("open-settings"), settings: $("settings-dialog"), clearAll: $("clear-all"),
    title: $("topbar-title"), modelChip: $("model-chip"), modelChipText: $("model-chip-text"),
    threadWrap: $("thread-wrap"), thread: $("thread"),
    error: $("error-banner"), form: $("prompt-form"), input: $("prompt-input"),
    send: $("send-btn"), sendLabel: $("send-label"), stop: $("stop-btn"),
    temp: $("temperature-input"), tempVal: $("temperature-value"),
    maxTok: $("max-tokens-input"), maxTokVal: $("max-tokens-value"),
    topK: $("top-k-input"), topKVal: $("top-k-value"), greedy: $("greedy-input"),
  };

  /* ---------- State & storage ---------- */
  const store = {
    get(key, fallback) {
      try {
        const raw = localStorage.getItem(key);
        return raw === null ? fallback : JSON.parse(raw);
      } catch (_) { return fallback; }
    },
    set(key, value) {
      try { localStorage.setItem(key, JSON.stringify(value)); } catch (_) { /* storage unavailable */ }
    },
  };

  const state = {
    conversations: store.get(KEY_CONVS, []),
    activeId: null,
    settings: { ...DEFAULTS, ...store.get(KEY_SETTINGS, {}) },
    pending: null, // { convId, controller }
    connected: false,
    model: null,
  };
  if (!Array.isArray(state.conversations)) state.conversations = [];

  const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  const activeConv = () => state.conversations.find((c) => c.id === state.activeId) || null;
  const persist = () => store.set(KEY_CONVS, state.conversations.slice(0, MAX_CONVS));

  /* ---------- Safe text helpers ---------- */
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const fmtNum = (n) => (typeof n === "number" ? n.toLocaleString("en-US") : "—");

  /* ---------- Syntax highlighting (small, dependency-free) ---------- */
  const KEYWORDS = new Set((
    "fn let mut pub struct enum impl trait use mod crate self Self match if else for while loop return break continue " +
    "const static as in where move async await unsafe type dyn ref true false None Some Ok Err " +
    "function var class new import export from default try catch throw typeof of def lambda pass with yield " +
    "elif and or not is null undefined void int float double char bool string"
  ).split(" "));
  const HASH_COMMENT = new Set(["py", "python", "sh", "bash", "shell", "toml", "yaml", "yml", "rb", "ruby"]);

  function highlight(code, lang) {
    const comment = HASH_COMMENT.has(lang) ? "#[^\\n]*" : "\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?\\*\\/";
    const re = new RegExp(
      `(${comment})|("(?:\\\\.|[^"\\\\\\n])*"|'(?:\\\\.|[^'\\\\\\n])*'|\`(?:\\\\.|[^\`\\\\])*\`)|(\\b\\d[\\d_.]*(?:e[+-]?\\d+)?\\b)|([A-Za-z_]\\w*)(\\s*\\()?`,
      "g"
    );
    let out = "";
    let last = 0;
    let m;
    while ((m = re.exec(code)) !== null) {
      out += esc(code.slice(last, m.index));
      if (m[1]) out += `<span class="tk-c">${esc(m[1])}</span>`;
      else if (m[2]) out += `<span class="tk-s">${esc(m[2])}</span>`;
      else if (m[3]) out += `<span class="tk-n">${esc(m[3])}</span>`;
      else if (KEYWORDS.has(m[4])) out += `<span class="tk-k">${esc(m[4])}</span>${esc(m[5] || "")}`;
      else if (m[5]) out += `<span class="tk-f">${esc(m[4])}</span>${esc(m[5])}`;
      else out += esc(m[4]);
      last = re.lastIndex;
    }
    return out + esc(code.slice(last));
  }

  /* ---------- Markdown renderer (escapes everything first) ---------- */
  function inline(text) {
    let s = esc(text);
    const codes = [];
    s = s.replace(/`([^`\n]+)`/g, (_, c) => `\u0000${codes.push(c) - 1}\u0000`);
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>");
    s = s.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[Number(i)]}</code>`);
  }

  function renderBlocks(text) {
    const lines = text.split("\n");
    const out = [];
    let para = [];
    let list = null; // { tag, items }
    let quote = [];

    const flushPara = () => { if (para.length) { out.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; } };
    const flushList = () => {
      if (list) { out.push(`<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.tag}>`); list = null; }
    };
    const flushQuote = () => { if (quote.length) { out.push(`<blockquote><p>${quote.map(inline).join("<br>")}</p></blockquote>`); quote = []; } };
    const flushAll = () => { flushPara(); flushList(); flushQuote(); };

    for (const line of lines) {
      let m;
      if (!line.trim()) { flushAll(); continue; }
      if ((m = /^(#{1,4})\s+(.*)$/.exec(line))) { flushAll(); out.push(`<h${m[1].length}>${inline(m[2])}</h${m[1].length}>`); continue; }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { flushAll(); out.push("<hr>"); continue; }
      if ((m = /^>\s?(.*)$/.exec(line))) { flushPara(); flushList(); quote.push(m[1]); continue; }
      if ((m = /^\s*[-*+]\s+(.*)$/.exec(line))) {
        flushPara(); flushQuote();
        if (!list || list.tag !== "ul") { flushList(); list = { tag: "ul", items: [] }; }
        list.items.push(m[1]); continue;
      }
      if ((m = /^\s*\d+[.)]\s+(.*)$/.exec(line))) {
        flushPara(); flushQuote();
        if (!list || list.tag !== "ol") { flushList(); list = { tag: "ol", items: [] }; }
        list.items.push(m[1]); continue;
      }
      flushList(); flushQuote();
      para.push(line);
    }
    flushAll();
    return out.join("");
  }

  function renderMarkdown(src) {
    const fence = /```([\w+#-]*)[^\n]*\n([\s\S]*?)(?:```|$)/g;
    let html = "";
    let last = 0;
    let m;
    while ((m = fence.exec(src)) !== null) {
      html += renderBlocks(src.slice(last, m.index));
      const lang = (m[1] || "").toLowerCase();
      const code = m[2].replace(/\n$/, "");
      html += `<div class="code-block"><div class="code-head"><span>${esc(lang || "text")}</span>` +
        `<button type="button" class="tool-btn" data-copy-code>Copy</button></div>` +
        `<pre><code>${highlight(code, lang)}</code></pre></div>`;
      last = fence.lastIndex;
      if (m[0].length === 0) fence.lastIndex++;
    }
    return html + renderBlocks(src.slice(last));
  }

  /* ---------- Clipboard ---------- */
  async function copyText(text, button) {
    const original = button.textContent;
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
    } catch (_) {
      button.textContent = "Copy failed";
    }
    setTimeout(() => { button.textContent = original; }, 1400);
  }

  /* ---------- Rendering ---------- */
  function showError(msg) { el.error.textContent = msg; el.error.hidden = false; }
  function clearError() { el.error.textContent = ""; el.error.hidden = true; }

  function renderHistory() {
    el.historyList.textContent = "";
    for (const conv of state.conversations) {
      const li = document.createElement("li");
      li.className = "history-item";
      if (conv.id === state.activeId) li.setAttribute("aria-current", "true");

      const open = document.createElement("button");
      open.type = "button";
      open.className = "open";
      open.dataset.id = conv.id;
      open.title = conv.title;
      open.textContent = conv.title;

      const del = document.createElement("button");
      del.type = "button";
      del.className = "icon-btn del";
      del.dataset.del = conv.id;
      del.setAttribute("aria-label", `Delete conversation: ${conv.title}`);
      del.innerHTML = '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="m4.5 4.5 7 7M11.5 4.5l-7 7" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>';

      li.append(open, del);
      el.historyList.appendChild(li);
    }
  }

  function messageNode(msg) {
    const wrap = document.createElement("article");
    wrap.className = `msg ${msg.role}`;

    const role = document.createElement("div");
    role.className = "msg-role";
    role.setAttribute("aria-hidden", "true");
    role.textContent = msg.role === "user" ? ">" : "rs";

    const head = document.createElement("div");
    head.className = "msg-head";
    const name = document.createElement("span");
    name.className = "msg-name";
    name.textContent = msg.role === "user" ? "You" : "RustTinyGPT";
    head.appendChild(name);
    if (msg.meta) {
      const meta = document.createElement("span");
      meta.className = "msg-meta";
      meta.textContent = msg.meta;
      head.appendChild(meta);
    }

    const body = document.createElement("div");
    body.className = "msg-body";
    if (msg.role === "user") {
      body.textContent = msg.content;
    } else {
      body.classList.add("md");
      body.innerHTML = renderMarkdown(msg.content);
    }

    wrap.append(role, head, body);

    if (msg.role === "assistant") {
      const tools = document.createElement("div");
      tools.className = "msg-tools";
      const copy = document.createElement("button");
      copy.type = "button";
      copy.className = "tool-btn";
      copy.dataset.copyMsg = "1";
      copy.textContent = "Copy";
      tools.appendChild(copy);
      body.after(tools);
      tools.style.gridColumn = "2";
    }
    wrap._raw = msg.content;
    return wrap;
  }

  function pendingNode() {
    const wrap = document.createElement("article");
    wrap.className = "msg assistant";
    wrap.setAttribute("aria-busy", "true");
    wrap.innerHTML =
      '<div class="msg-role" aria-hidden="true">rs</div>' +
      '<div class="msg-head"><span class="msg-name">RustTinyGPT</span></div>' +
      '<div class="msg-body"><span class="pending"><i></i>Running forward passes</span></div>';
    return wrap;
  }

  function emptyNode() {
    const wrap = document.createElement("section");
    wrap.className = "empty";
    wrap.innerHTML =
      '<h2>Start a passage<span class="caret" aria-hidden="true"></span></h2>' +
      "<p>RustTinyGPT predicts the next character, one at a time. Give it the opening of a scene, a speaker label, or a sentence and it will keep writing in the style of its training data.</p>";
    const list = document.createElement("div");
    list.className = "starters";
    for (const text of STARTERS) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "starter";
      b.dataset.prompt = text;
      b.textContent = text.replace(/\n/g, "\u21b5");
      list.appendChild(b);
    }
    wrap.appendChild(list);
    return wrap;
  }

  function renderThread() {
    const conv = activeConv();
    el.thread.textContent = "";
    el.title.textContent = conv ? conv.title : "New conversation";
    document.title = conv ? `${conv.title} · RustTinyGPT` : "RustTinyGPT";

    if (!conv || conv.messages.length === 0) {
      if (!(state.pending && conv && state.pending.convId === conv.id)) el.thread.appendChild(emptyNode());
    } else {
      for (const m of conv.messages) el.thread.appendChild(messageNode(m));
    }
    if (state.pending && conv && state.pending.convId === conv.id) el.thread.appendChild(pendingNode());
    scrollToEnd();
  }

  function scrollToEnd() {
    el.threadWrap.scrollTop = el.threadWrap.scrollHeight;
  }

  function renderAll() {
    renderHistory();
    renderThread();
    updateComposer();
  }

  function updateComposer() {
    const busy = !!state.pending;
    const hasText = el.input.value.trim().length > 0;
    el.send.disabled = busy || !hasText || !state.connected;
    el.sendLabel.textContent = busy ? "Generating" : "Generate";
    el.stop.hidden = !busy;
    el.input.setAttribute("aria-busy", String(busy));
  }

  function autosize() {
    el.input.style.height = "auto";
    el.input.style.height = Math.min(el.input.scrollHeight, 240) + "px";
  }

  /* ---------- Conversations ---------- */
  function newConversation() {
    state.activeId = null;
    clearError();
    renderAll();
    el.input.focus();
    closeSidebarIfMobile();
  }

  function openConversation(id) {
    if (!state.conversations.some((c) => c.id === id)) return;
    state.activeId = id;
    clearError();
    renderAll();
    closeSidebarIfMobile();
  }

  function deleteConversation(id) {
    if (state.pending && state.pending.convId === id) state.pending.controller.abort();
    state.conversations = state.conversations.filter((c) => c.id !== id);
    if (state.activeId === id) state.activeId = null;
    persist();
    renderAll();
  }

  function titleFrom(prompt) {
    const t = prompt.replace(/\s+/g, " ").trim();
    return t.length > 42 ? t.slice(0, 41) + "\u2026" : t || "Untitled";
  }

  /* ---------- Sidebar ---------- */
  const isMobile = () => window.matchMedia("(max-width: 800px)").matches;

  function setSidebar(open) {
    el.app.dataset.sidebar = open ? "open" : "closed";
    el.scrim.hidden = !(open && isMobile());
    el.openSidebar.setAttribute("aria-expanded", String(open));
    if (!isMobile()) store.set(KEY_SIDEBAR, open);
  }
  function closeSidebarIfMobile() { if (isMobile()) setSidebar(false); }

  /* ---------- Settings ---------- */
  function applySettingsToUI() {
    const s = state.settings;
    el.temp.value = s.temperature;
    el.maxTok.value = s.maxTokens;
    el.topK.value = s.topK;
    el.greedy.checked = s.greedy;
    el.tempVal.textContent = Number(el.temp.value).toFixed(2);
    el.maxTokVal.textContent = el.maxTok.value;
    el.topKVal.textContent = el.topK.value;
    el.temp.disabled = s.greedy;
    el.topK.disabled = s.greedy;
  }

  function readSettingsFromUI() {
    state.settings = {
      temperature: parseFloat(el.temp.value),
      maxTokens: parseInt(el.maxTok.value, 10),
      topK: parseInt(el.topK.value, 10),
      greedy: el.greedy.checked,
    };
    store.set(KEY_SETTINGS, state.settings);
    applySettingsToUI();
  }

  /* ---------- Backend ---------- */
  function setStatus(kind, text) {
    el.statusDot.dataset.state = kind;
    el.statusText.textContent = text;
    state.connected = kind === "ok";
    updateComposer();
  }

  async function loadHealthAndModel() {
    setStatus("loading", "Connecting");
    try {
      const healthRes = await fetch(`${API_BASE}/api/health`);
      const health = await healthRes.json();

      if (!healthRes.ok || !health.model_loaded) {
        setStatus("err", "Model not loaded");
        $("info-status").textContent = "Not trained";
        el.modelChipText.textContent = "model: not loaded";
        showError("The backend is running, but no trained model checkpoint is loaded. Train a model, then reload.");
        return;
      }
      setStatus("ok", "Model ready");
      clearError();

      const modelRes = await fetch(`${API_BASE}/api/model`);
      const info = await modelRes.json();
      if (!modelRes.ok) throw new Error(info.error || "Failed to load model metadata");
      state.model = info;

      $("info-arch").textContent = `${info.num_layers}L \u00b7 ${info.num_heads}H \u00b7 ${info.embed_dim}D \u00b7 FFN ${info.ffn_dim}`;
      $("info-vocab").textContent = fmtNum(info.vocab_size);
      $("info-params").textContent = fmtNum(info.parameter_count);
      $("info-ctx").textContent = `${info.context_length} tokens`;
      $("info-dataset").textContent = info.dataset_name || "—";
      $("info-tokenizer").textContent = info.tokenizer || "char";
      $("info-status").textContent = "Loaded (CPU)";
      el.modelChipText.textContent =
        `${info.num_layers}L/${info.embed_dim}D \u00b7 ${fmtNum(info.parameter_count)} params`;

      if (typeof info.vocab_size === "number" && info.vocab_size > 0) {
        el.topK.max = String(info.vocab_size);
        if (state.settings.topK > info.vocab_size) { el.topK.value = info.vocab_size; readSettingsFromUI(); }
      }
    } catch (err) {
      setStatus("err", "Disconnected");
      showError(`Unable to reach the Rust backend: ${err.message}`);
    }
  }

  async function loadTrainingLog() {
    const container = $("loss-chart-container");
    try {
      const res = await fetch(`${API_BASE}/api/training-log`);
      const data = await res.json();
      const entries = Array.isArray(data.entries) ? data.entries : [];
      if (entries.length === 0) {
        container.innerHTML = '<span class="muted">No training log entries found yet.</span>';
        return;
      }
      const last = entries[entries.length - 1];
      $("latest-train-loss").textContent = last.train_loss.toFixed(4);
      $("latest-val-loss").textContent = last.val_loss.toFixed(4);
      $("log-iters-badge").textContent = `${last.iter} iters`;
      renderLossChart(container, entries);
    } catch (_) {
      container.innerHTML = '<span class="muted">Unable to load training log.</span>';
    }
  }

  function renderLossChart(container, entries) {
    const W = 400, H = 150, padL = 38, padR = 10, padT = 10, padB = 22;
    const maxIter = Math.max(entries[entries.length - 1].iter, 1);
    let lo = Infinity, hi = -Infinity;
    for (const e of entries) {
      lo = Math.min(lo, e.train_loss, e.val_loss);
      hi = Math.max(hi, e.train_loss, e.val_loss);
    }
    if (Math.abs(hi - lo) < 1e-4) { hi += 0.5; lo = Math.max(0, lo - 0.5); }
    const x = (it) => padL + (it / maxIter) * (W - padL - padR);
    const y = (v) => padT + (1 - (v - lo) / (hi - lo)) * (H - padT - padB);
    const pts = (key) => entries.map((e) => `${x(e.iter).toFixed(1)},${y(e[key]).toFixed(1)}`).join(" ");
    const txt = 'fill="#84817a" font-size="10" font-family="ui-monospace,Menlo,monospace"';

    container.innerHTML =
      `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Training and validation loss over iterations">` +
      `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#272729"/>` +
      `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#272729"/>` +
      `<text x="2" y="${padT + 8}" ${txt}>${hi.toFixed(2)}</text>` +
      `<text x="2" y="${H - padB}" ${txt}>${lo.toFixed(2)}</text>` +
      `<text x="${padL}" y="${H - 6}" ${txt}>0</text>` +
      `<text x="${W - padR}" y="${H - 6}" text-anchor="end" ${txt}>${maxIter}</text>` +
      `<polyline fill="none" stroke="#ffa047" stroke-width="1.75" points="${pts("train_loss")}"/>` +
      `<polyline fill="none" stroke="#8fb4d9" stroke-width="1.75" stroke-dasharray="4 3" points="${pts("val_loss")}"/>` +
      `</svg>`;
  }

  async function generate() {
    if (state.pending) return;
    const prompt = el.input.value;
    if (!prompt.trim()) return;
    clearError();

    const { maxTokens, temperature, topK, greedy } = state.settings;
    let conv = activeConv();
    if (!conv) {
      conv = { id: uid(), title: titleFrom(prompt), messages: [] };
      state.conversations.unshift(conv);
      state.activeId = conv.id;
    }
    conv.messages.push({ role: "user", content: prompt });
    persist();

    const controller = new AbortController();
    state.pending = { convId: conv.id, controller };
    el.input.value = "";
    autosize();
    renderAll();

    try {
      const res = await fetch(`${API_BASE}/api/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, max_tokens: maxTokens, temperature, top_k: topK, greedy }),
        signal: controller.signal,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `Server returned status ${res.status}`);

      const mode = greedy ? "greedy" : `temp=${temperature.toFixed(2)}, top_k=${topK}`;
      const target = state.conversations.find((c) => c.id === conv.id);
      if (target) {
        target.messages.push({
          role: "assistant",
          content: data.generated_text || "",
          meta: `${data.generated_tokens} tokens \u00b7 ${mode}`,
        });
        persist();
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        showError(`Generation failed: ${err.message}`);
        if (err instanceof TypeError) setStatus("err", "Disconnected");
      }
    } finally {
      state.pending = null;
      renderAll();
      el.input.focus();
    }
  }

  /* ---------- Events (each bound exactly once) ---------- */
  function bindEvents() {
    el.form.addEventListener("submit", (e) => { e.preventDefault(); generate(); });

    el.input.addEventListener("input", () => { autosize(); updateComposer(); });
    el.input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        if (!el.send.disabled) el.form.requestSubmit();
      }
    });

    el.stop.addEventListener("click", () => { if (state.pending) state.pending.controller.abort(); });
    el.newChat.addEventListener("click", newConversation);
    el.collapse.addEventListener("click", () => setSidebar(false));
    el.openSidebar.addEventListener("click", () => setSidebar(true));
    el.scrim.addEventListener("click", () => setSidebar(false));
    el.statusBtn.addEventListener("click", () => { loadHealthAndModel(); loadTrainingLog(); });

    el.historyList.addEventListener("click", (e) => {
      const del = e.target.closest("[data-del]");
      if (del) { deleteConversation(del.dataset.del); return; }
      const open = e.target.closest("button.open");
      if (open) openConversation(open.dataset.id);
    });

    el.thread.addEventListener("click", (e) => {
      const starter = e.target.closest(".starter");
      if (starter) {
        el.input.value = starter.dataset.prompt;
        autosize(); updateComposer(); el.input.focus();
        el.input.setSelectionRange(el.input.value.length, el.input.value.length);
        return;
      }
      const codeBtn = e.target.closest("[data-copy-code]");
      if (codeBtn) {
        copyText(codeBtn.closest(".code-block").querySelector("code").textContent, codeBtn);
        return;
      }
      const msgBtn = e.target.closest("[data-copy-msg]");
      if (msgBtn) copyText(msgBtn.closest(".msg")._raw || "", msgBtn);
    });

    const openSettings = () => { if (!el.settings.open) el.settings.showModal(); };
    el.openSettings.addEventListener("click", openSettings);
    el.modelChip.addEventListener("click", openSettings);
    el.settings.addEventListener("click", (e) => { if (e.target === el.settings) el.settings.close(); });

    [el.temp, el.maxTok, el.topK, el.greedy].forEach((c) => c.addEventListener("input", readSettingsFromUI));

    el.clearAll.addEventListener("click", () => {
      if (!state.conversations.length) return;
      if (!confirm("Delete all saved conversations? This cannot be undone.")) return;
      if (state.pending) state.pending.controller.abort();
      state.conversations = [];
      state.activeId = null;
      persist();
      renderAll();
      el.settings.close();
    });

    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); newConversation(); }
      if (e.key === "Escape" && isMobile() && el.app.dataset.sidebar === "open") setSidebar(false);
    });

    window.matchMedia("(max-width: 800px)").addEventListener("change", (e) => {
      setSidebar(e.matches ? false : store.get(KEY_SIDEBAR, true));
    });
  }

  /* ---------- Init ---------- */
  function init() {
    applySettingsToUI();
    setSidebar(isMobile() ? false : store.get(KEY_SIDEBAR, true));
    bindEvents();
    renderAll();
    loadHealthAndModel();
    loadTrainingLog();
  }

  init();
})();
