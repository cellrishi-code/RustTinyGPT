const apiBase = "";

const statusPill = document.getElementById("status-pill");
const errorBanner = document.getElementById("error-banner");
const messagesArea = document.getElementById("messages-area");
const promptForm = document.getElementById("prompt-form");
const promptInput = document.getElementById("prompt-input");
const sendBtn = document.getElementById("send-btn");
const clearBtn = document.getElementById("clear-btn");
const loadingIndicator = document.getElementById("loading-indicator");

const tempInput = document.getElementById("temperature-input");
const tempValue = document.getElementById("temperature-value");
const maxTokensInput = document.getElementById("max-tokens-input");
const maxTokensValue = document.getElementById("max-tokens-value");
const topKInput = document.getElementById("top-k-input");
const topKValue = document.getElementById("top-k-value");
const greedyInput = document.getElementById("greedy-input");

let conversationHasItems = false;

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.classList.add("hidden");
}

function formatNumber(n) {
  return typeof n === "number" ? n.toLocaleString("en-US") : "—";
}

function updateSliderLabels() {
  tempValue.textContent = Number(tempInput.value).toFixed(2);
  maxTokensValue.textContent = maxTokensInput.value;
  topKValue.textContent = topKInput.value;
}

tempInput.addEventListener("input", updateSliderLabels);
maxTokensInput.addEventListener("input", updateSliderLabels);
topKInput.addEventListener("input", updateSliderLabels);
greedyInput.addEventListener("change", () => {
  const isGreedy = greedyInput.checked;
  tempInput.disabled = isGreedy;
  topKInput.disabled = isGreedy;
});

document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    promptInput.value = btn.getAttribute("data-prompt") || "";
    promptInput.focus();
  });
});

clearBtn.addEventListener("click", () => {
  conversationHasItems = false;
  messagesArea.innerHTML =
    '<div class="empty-state">Submit a prompt below to run autoregressive inference on the locally trained RustTinyGPT weights.</div>';
  clearError();
});

async function loadHealthAndModel() {
  try {
    const healthRes = await fetch(`${apiBase}/api/health`);
    const health = await healthRes.json();

    if (!healthRes.ok || !health.model_loaded) {
      statusPill.textContent = "Model Not Loaded";
      statusPill.className = "status-pill status-err";
      document.getElementById("info-status").textContent = "Not trained";
      showError("Backend is running, but no trained model checkpoint is loaded.");
      return;
    }

    statusPill.textContent = "Model Ready";
    statusPill.className = "status-pill status-ok";

    const modelRes = await fetch(`${apiBase}/api/model`);
    const info = await modelRes.json();
    if (!modelRes.ok) {
      throw new Error(info.error || "Failed to load model metadata");
    }

    document.getElementById("info-arch").textContent =
      `${info.num_layers}L · ${info.num_heads}H · ${info.embed_dim}D · FFN ${info.ffn_dim}`;
    document.getElementById("info-vocab").textContent = formatNumber(info.vocab_size);
    document.getElementById("info-params").textContent = formatNumber(info.parameter_count);
    document.getElementById("info-ctx").textContent = `${info.context_length} tokens`;
    document.getElementById("info-dataset").textContent = info.dataset_name || "—";
    document.getElementById("info-tokenizer").textContent = info.tokenizer || "char";
    document.getElementById("info-status").textContent = "Loaded (CPU)";
  } catch (err) {
    statusPill.textContent = "Disconnected";
    statusPill.className = "status-pill status-err";
    showError(`Unable to reach Rust backend: ${err.message}`);
  }
}

async function loadTrainingLog() {
  const container = document.getElementById("loss-chart-container");
  try {
    const res = await fetch(`${apiBase}/api/training-log`);
    const data = await res.json();
    const entries = Array.isArray(data.entries) ? data.entries : [];

    if (entries.length === 0) {
      container.innerHTML = '<div class="chart-empty">No training log entries found yet.</div>';
      return;
    }

    const last = entries[entries.length - 1];
    document.getElementById("latest-train-loss").textContent = last.train_loss.toFixed(4);
    document.getElementById("latest-val-loss").textContent = last.val_loss.toFixed(4);
    document.getElementById("log-iters-badge").textContent = `${last.iter} iters`;

    renderLossChart(container, entries);
  } catch (_) {
    container.innerHTML = '<div class="chart-empty">Unable to load training log.</div>';
  }
}

function renderLossChart(container, entries) {
  const width = 290;
  const height = 115;
  const padL = 34;
  const padR = 10;
  const padT = 10;
  const padB = 20;

  const maxIter = Math.max(entries[entries.length - 1].iter, 1);
  let minLoss = Infinity;
  let maxLoss = -Infinity;
  for (const e of entries) {
    minLoss = Math.min(minLoss, e.train_loss, e.val_loss);
    maxLoss = Math.max(maxLoss, e.train_loss, e.val_loss);
  }
  if (Math.abs(maxLoss - minLoss) < 1e-4) {
    maxLoss += 0.5;
    minLoss = Math.max(0, minLoss - 0.5);
  }

  const mapX = (it) => padL + (it / maxIter) * (width - padL - padR);
  const mapY = (loss) =>
    padT + (1 - (loss - minLoss) / (maxLoss - minLoss)) * (height - padT - padB);

  const trainPoints = entries.map((e) => `${mapX(e.iter).toFixed(1)},${mapY(e.train_loss).toFixed(1)}`).join(" ");
  const valPoints = entries.map((e) => `${mapX(e.iter).toFixed(1)},${mapY(e.val_loss).toFixed(1)}`).join(" ");

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" aria-label="Training and Validation Loss Chart">
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${height - padB}" stroke="#252c38" stroke-width="1" />
      <line x1="${padL}" y1="${height - padB}" x2="${width - padR}" y2="${height - padB}" stroke="#252c38" stroke-width="1" />
      <text x="2" y="${padT + 8}" fill="#8b95a7" font-size="9" font-family="monospace">${maxLoss.toFixed(2)}</text>
      <text x="2" y="${height - padB}" fill="#8b95a7" font-size="9" font-family="monospace">${minLoss.toFixed(2)}</text>
      <text x="${padL}" y="${height - 5}" fill="#8b95a7" font-size="9" font-family="monospace">0</text>
      <text x="${width - 36}" y="${height - 5}" fill="#8b95a7" font-size="9" font-family="monospace">${maxIter}</text>
      <polyline fill="none" stroke="#10b981" stroke-width="2" points="${trainPoints}" />
      <polyline fill="none" stroke="#38bdf8" stroke-width="2" stroke-dasharray="3 2" points="${valPoints}" />
    </svg>
  `;
}

function appendMessage(promptText, generatedText, metaLabel) {
  if (!conversationHasItems) {
    messagesArea.innerHTML = "";
    conversationHasItems = true;
  }

  const card = document.createElement("div");
  card.className = "message-card";

  const meta = document.createElement("div");
  meta.className = "message-meta";
  meta.textContent = metaLabel;

  const body = document.createElement("pre");
  body.className = "message-body";

  const pSpan = document.createElement("span");
  pSpan.className = "prompt-span";
  pSpan.textContent = promptText;

  const gSpan = document.createElement("span");
  gSpan.className = "generated-span";
  gSpan.textContent = generatedText;

  body.appendChild(pSpan);
  body.appendChild(gSpan);
  card.appendChild(meta);
  card.appendChild(body);
  messagesArea.appendChild(card);
  messagesArea.scrollTop = messagesArea.scrollHeight;
}

promptForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  clearError();

  const prompt = promptInput.value;
  const maxTokens = parseInt(maxTokensInput.value, 10);
  const temperature = parseFloat(tempInput.value);
  const topK = parseInt(topKInput.value, 10);
  const greedy = greedyInput.checked;

  sendBtn.disabled = true;
  loadingIndicator.classList.remove("hidden");

  try {
    const res = await fetch(`${apiBase}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        max_tokens: maxTokens,
        temperature,
        top_k: topK,
        greedy,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `Server returned status ${res.status}`);
    }

    const modeDesc = greedy ? "greedy" : `temp=${temperature.toFixed(2)}, top_k=${topK}`;
    appendMessage(
      data.prompt || prompt,
      data.generated_text || "",
      `Generated ${data.generated_tokens} tokens (${modeDesc})`
    );
  } catch (err) {
    showError(`Generation failed: ${err.message}`);
  } finally {
    sendBtn.disabled = false;
    loadingIndicator.classList.add("hidden");
  }
});

promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    promptForm.requestSubmit();
  }
});

updateSliderLabels();
loadHealthAndModel();
loadTrainingLog();
