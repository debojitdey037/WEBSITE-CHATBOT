const metaScheme = document.querySelector('meta[name="color-scheme"]');
const themeToggleBtn = document.getElementById("theme-toggle");
const providerBadge = document.getElementById("provider-badge");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const textForm = document.getElementById("text-form");
const docTitleInput = document.getElementById("doc-title");
const docContentInput = document.getElementById("doc-content");
const ingestStatus = document.getElementById("ingest-status");
const docList = document.getElementById("doc-list");
const docCount = document.getElementById("doc-count");
const loadSampleBtn = document.getElementById("load-sample-btn");
const chatLog = document.getElementById("chat-log");
const emptyState = document.getElementById("empty-state");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const clearChatBtn = document.getElementById("clear-chat-btn");

const conversationHistory = [];
const systemDarkQuery = window.matchMedia("(prefers-color-scheme: dark)");

function getRenderedScheme() {
  const current = metaScheme.content;
  if (current === "light" || current === "dark") {
    return current;
  }
  return systemDarkQuery.matches ? "dark" : "light";
}

function applyThemeToggle() {
  const target = getRenderedScheme() === "dark" ? "light" : "dark";
  const systemScheme = systemDarkQuery.matches ? "dark" : "light";
  try {
    if (target === systemScheme) {
      localStorage.removeItem("color-scheme");
      metaScheme.content = "light dark";
    } else {
      localStorage.setItem("color-scheme", target);
      metaScheme.content = target;
    }
  } catch {
    metaScheme.content = target === systemScheme ? "light dark" : target;
  }
}

themeToggleBtn.addEventListener("click", applyThemeToggle);
window.addEventListener("storage", (event) => {
  if (event.key === "color-scheme") {
    metaScheme.content =
      event.newValue === "light" || event.newValue === "dark"
        ? event.newValue
        : "light dark";
  }
});

function setStatus(message, isError = false) {
  ingestStatus.textContent = message;
  ingestStatus.classList.toggle("error", isError);
}

async function fetchJSON(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`);
  }
  return data;
}

async function refreshStatusAndDocs() {
  try {
    const [health, docsData] = await Promise.all([
      fetchJSON("/api/health"),
      fetchJSON("/api/documents"),
    ]);
    providerBadge.textContent = `Mode: ${health.provider}`;
    renderDocuments(docsData.documents || []);
  } catch (err) {
    setStatus(err.message, true);
  }
}

function renderDocuments(documents) {
  docCount.textContent = String(documents.length);
  docList.replaceChildren();

  if (documents.length === 0) {
    const empty = document.createElement("li");
    empty.className = "status-msg";
    empty.textContent = "No documents indexed yet.";
    docList.append(empty);
    return;
  }

  for (const doc of documents) {
    const item = document.createElement("li");
    item.className = "doc-item";

    const meta = document.createElement("div");
    meta.className = "doc-meta";

    const title = document.createElement("span");
    title.className = "doc-title";
    title.textContent = doc.title;
    title.title = doc.title;

    const sub = document.createElement("span");
    sub.className = "doc-sub";
    sub.textContent = `${doc.chunk_count} chunks · ${doc.char_count} chars`;

    meta.append(title, sub);

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "btn btn-small btn-ghost";
    removeBtn.textContent = "Remove";
    removeBtn.setAttribute("aria-label", `Remove ${doc.title}`);
    removeBtn.addEventListener("click", () => deleteDocument(doc.id));

    item.append(meta, removeBtn);
    docList.append(item);
  }
}

async function deleteDocument(docId) {
  try {
    await fetchJSON(`/api/documents/${encodeURIComponent(docId)}`, {
      method: "DELETE",
    });
    setStatus("Document removed.");
    await refreshStatusAndDocs();
  } catch (err) {
    setStatus(err.message, true);
  }
}

async function uploadFiles(files) {
  if (!files || files.length === 0) return;
  setStatus(`Uploading ${files.length} file(s)…`);

  for (const file of files) {
    const formData = new FormData();
    formData.append("file", file);
    try {
      await fetchJSON("/api/documents/upload", {
        method: "POST",
        body: formData,
      });
    } catch (err) {
      setStatus(`Failed to upload ${file.name}: ${err.message}`, true);
      return;
    }
  }

  setStatus(`Indexed ${files.length} file(s).`);
  fileInput.value = "";
  await refreshStatusAndDocs();
}

fileInput.addEventListener("change", (event) => {
  uploadFiles(event.target.files);
});

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragover");
  uploadFiles(event.dataTransfer?.files);
});

textForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const title = docTitleInput.value.trim();
  const content = docContentInput.value.trim();
  if (!title || !content) return;

  setStatus("Indexing note…");
  try {
    await fetchJSON("/api/documents/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, content }),
    });
    docTitleInput.value = "";
    docContentInput.value = "";
    setStatus(`Indexed "${title}".`);
    await refreshStatusAndDocs();
  } catch (err) {
    setStatus(err.message, true);
  }
});

loadSampleBtn.addEventListener("click", async () => {
  setStatus("Loading sample knowledge base…");
  const sampleTitle = "RAG Architecture Guide";
  const sampleContent = [
    "Retrieval-Augmented Generation (RAG) combines information retrieval with text generation.",
    "During ingestion, documents are parsed, split into overlapping chunks, and indexed into a vector or lexical store.",
    "At query time, the retriever finds the top-k most relevant chunks for the user's question.",
    "The generator receives both the question and the retrieved chunks so its answer stays grounded in verifiable sources and includes citations.",
    "This website supports OpenAI, Google Gemini, Ollama, and an offline local extractive mode when no API key is configured."
  ].join("\n\n");

  try {
    await fetchJSON("/api/documents/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: sampleTitle, content: sampleContent }),
    });
    setStatus("Sample document indexed.");
    await refreshStatusAndDocs();
  } catch (err) {
    setStatus(err.message, true);
  }
});

function appendMessage(role, text, sources = []) {
  if (emptyState && emptyState.parentElement) {
    emptyState.remove();
  }

  const wrapper = document.createElement("article");
  wrapper.className = `message ${role}`;

  const roleLabel = document.createElement("span");
  roleLabel.className = "message-role";
  roleLabel.textContent = role === "user" ? "You" : "Assistant";

  const body = document.createElement("div");
  body.textContent = text;

  wrapper.append(roleLabel, body);

  if (sources.length > 0) {
    const details = document.createElement("details");
    details.className = "sources-box";

    const summary = document.createElement("summary");
    summary.textContent = `Sources (${sources.length})`;
    details.append(summary);

    for (const src of sources) {
      const item = document.createElement("div");
      item.className = "source-item";

      const header = document.createElement("div");
      header.className = "source-header";
      header.textContent = `[Source ${src.index}] ${src.doc_title} · score ${src.score}`;

      const excerpt = document.createElement("p");
      excerpt.className = "source-excerpt";
      excerpt.textContent = src.excerpt;

      item.append(header, excerpt);
      details.append(item);
    }

    wrapper.append(details);
  }

  chatLog.append(wrapper);
  chatLog.scrollTop = chatLog.scrollHeight;
}

async function sendQuestion() {
  const question = questionInput.value.trim();
  if (!question) return;

  appendMessage("user", question);
  questionInput.value = "";
  sendBtn.disabled = true;

  try {
    const data = await fetchJSON("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        history: conversationHistory.slice(-6),
      }),
    });
    conversationHistory.push({ role: "user", content: question });
    conversationHistory.push({ role: "assistant", content: data.answer });
    appendMessage("assistant", data.answer, data.sources || []);
  } catch (err) {
    appendMessage("assistant", `Error: ${err.message}`);
  } finally {
    sendBtn.disabled = false;
    questionInput.focus();
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendQuestion();
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

clearChatBtn.addEventListener("click", () => {
  conversationHistory.length = 0;
  chatLog.replaceChildren(emptyState);
});

refreshStatusAndDocs();
