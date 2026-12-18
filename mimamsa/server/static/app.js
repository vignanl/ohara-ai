// State
let conversationId = crypto.randomUUID();
let isQuerying = false;

// ── Init ──────────────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
  updateConvIdDisplay();
  checkHealth();
  loadDocuments();
  setupTextarea();
  // Register service worker
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }
});

// ── Health check ──────────────────────────────────────────────────────────────

async function checkHealth() {
  try {
    const r = await fetch("/api/health");
    if (r.ok) setHealth(true);
    else setHealth(false);
  } catch {
    setHealth(false);
  }
}

function setHealth(ok) {
  document.getElementById("health-dot").className = "health-dot " + (ok ? "ok" : "error");
  document.getElementById("health-text").textContent = ok ? "connected" : "offline";
}

// ── Conversation ──────────────────────────────────────────────────────────────

function newConversation() {
  conversationId = crypto.randomUUID();
  updateConvIdDisplay();
  document.getElementById("messages").innerHTML =
    '<div class="empty-state">Ask anything about your indexed documents.</div>';
}

function updateConvIdDisplay() {
  document.getElementById("conv-id").textContent = "conv: " + conversationId.slice(0, 8) + "…";
}

// ── Ingest modal ──────────────────────────────────────────────────────────────

function openIngestModal() {
  document.getElementById("ingest-modal").classList.add("open");
  document.getElementById("ingest-path").focus();
}

function closeIngestModal() {
  document.getElementById("ingest-modal").classList.remove("open");
}

document.getElementById("ingest-modal").addEventListener("click", (e) => {
  if (e.target === e.currentTarget) closeIngestModal();
});

async function runIngest() {
  const path = document.getElementById("ingest-path").value.trim();
  if (!path) { alert("Please enter a folder path."); return; }

  const exts = document.getElementById("ingest-exts").value
    .split(",").map(e => e.trim()).filter(Boolean);
  const force = document.getElementById("force-reindex").checked;

  setIngestStatus("Ingesting… this may take a while for large folders.", "");
  closeIngestModal();

  try {
    const r = await fetch("/api/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path, extensions: exts, force_reindex: force }),
    });
    let data;
    try { data = await r.json(); } catch { throw new Error(`Server error (${r.status})`); }
    if (!r.ok) throw new Error(data.detail || "Ingest failed");

    const msg = `Indexed ${data.indexed} · Skipped ${data.skipped}` +
      (data.errors.length ? ` · ${data.errors.length} error(s)` : "");
    setIngestStatus(msg, data.errors.length ? "error" : "success");
    loadDocuments();
  } catch (err) {
    setIngestStatus("Error: " + err.message, "error");
  }
}

function setIngestStatus(text, cls) {
  const el = document.getElementById("ingest-status");
  el.textContent = text;
  el.className = cls;
}

// ── Document list ─────────────────────────────────────────────────────────────

async function loadDocuments() {
  try {
    const r = await fetch("/api/documents?limit=200");
    if (!r.ok) return;
    const data = await r.json();
    renderDocList(data.documents);
  } catch {
    // Server may not be ready yet; silently ignore
  }
}

function renderDocList(docs) {
  const el = document.getElementById("doc-list");
  if (!docs || docs.length === 0) {
    el.innerHTML = '<div class="empty-state">No documents indexed yet.<br>Click Ingest to add a folder.</div>';
    return;
  }
  el.innerHTML = docs.map(d => {
    const name = d.path.split("/").pop();
    return `<div class="doc-card">
      <div class="doc-name">${escHtml(name)}</div>
      <div class="doc-path">${escHtml(d.path)}</div>
    </div>`;
  }).join("");
}

// ── Query ─────────────────────────────────────────────────────────────────────

function setupTextarea() {
  const ta = document.getElementById("question");
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendQuery();
    }
  });
  ta.addEventListener("input", () => {
    ta.style.height = "auto";
    ta.style.height = Math.min(ta.scrollHeight, 160) + "px";
  });
}

async function sendQuery() {
  if (isQuerying) return;
  const ta = document.getElementById("question");
  const question = ta.value.trim();
  if (!question) return;

  ta.value = "";
  ta.style.height = "auto";
  isQuerying = true;
  document.getElementById("send-btn").disabled = true;

  const messagesEl = document.getElementById("messages");
  // Clear empty state if present
  const empty = messagesEl.querySelector(".empty-state");
  if (empty) empty.remove();

  appendMessage("user", question);
  const thinkingEl = appendThinking();

  try {
    const r = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, conversation_id: conversationId }),
    });
    let data;
    try { data = await r.json(); } catch { throw new Error(`Server error (${r.status})`); }
    if (!r.ok) throw new Error(data.detail || "Query failed");

    thinkingEl.remove();
    appendAssistantMessage(data.answer, data.sources, data.elapsed_ms);
  } catch (err) {
    thinkingEl.remove();
    appendMessage("assistant", "Error: " + err.message);
  } finally {
    isQuerying = false;
    document.getElementById("send-btn").disabled = false;
    ta.focus();
  }
}

function appendMessage(role, text) {
  const el = document.getElementById("messages");
  const div = document.createElement("div");
  div.className = `msg msg-${role}`;
  div.innerHTML = `<div class="bubble">${escHtml(text)}</div>`;
  el.appendChild(div);
  el.scrollTop = el.scrollHeight;
  return div;
}

function appendThinking() {
  const el = document.getElementById("messages");
  const div = document.createElement("div");
  div.className = "msg msg-assistant";
  div.innerHTML = `<div class="bubble thinking">Thinking…</div>`;
  el.appendChild(div);
  el.scrollTop = el.scrollHeight;
  return div;
}

function appendAssistantMessage(answer, sources, elapsedMs) {
  const el = document.getElementById("messages");
  const div = document.createElement("div");
  div.className = "msg msg-assistant";

  let sourcesHtml = "";
  if (sources && sources.length > 0) {
    sourcesHtml = `<div class="sources">` + sources.map(s => {
      const fname = s.path.split("/").pop();
      const score = (s.rerank_score * 100).toFixed(0);
      return `<div class="source-card">
        <div class="source-file">${escHtml(fname)}</div>
        <div class="source-score">relevance: ${score}% · chunk #${s.chunk_index}</div>
        <div class="source-snippet">${escHtml(s.snippet)}…</div>
      </div>`;
    }).join("") + `</div>`;
  }

  const elapsed = elapsedMs > 1000 ? (elapsedMs / 1000).toFixed(1) + "s" : elapsedMs + "ms";
  div.innerHTML = `
    <div class="bubble">${escHtml(answer)}</div>
    ${sourcesHtml}
    <div style="font-size:11px;color:var(--muted);margin-top:6px;">${elapsed}</div>
  `;
  el.appendChild(div);
  el.scrollTop = el.scrollHeight;
}

// ── Utils ─────────────────────────────────────────────────────────────────────

function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
