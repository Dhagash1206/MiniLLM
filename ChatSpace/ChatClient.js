// Chat logic: conversation state, the model worker and the page's controls (the page itself is built by ChatPage.js).
import {
  appendMessage,
  buildPage,
  renderReply,
  showLoadError,
  showNoReply,
  showReplyError,
  typingCursor,
} from "./ChatPage.js";
import { setDisabled } from "./ChatStyles.js";

// Static Spaces expose Space variables here; `?model=user/repo` overrides for local testing.
const MODEL_REPO = new URLSearchParams(location.search).get("model")
  || window.huggingface?.variables?.MODEL_REPO
  || "your-username/minillm-125m-chat";

const page = buildPage();
const history = [];
const fileProgress = new Map();
let modelReady = false;
let activeReply = null; // { bubble, text, cursor } while a reply is streaming

const worker = new Worker(new URL("./ModelWorker.js", import.meta.url), { type: "module" });

function addMessage(role, text) {
  page.emptyState.hidden = true;
  const bubble = appendMessage(page.conversation, role);
  if (role === "assistant") {
    renderReply(bubble, text);
  } else {
    bubble.textContent = text;
  }
  bubble.scrollIntoView({ block: "end" });
  return bubble;
}

function readSettings() {
  return {
    system_prompt: page.systemPrompt.value,
    max_new_tokens: Number(page.sliders.max_new_tokens.value),
    temperature: Number(page.sliders.temperature.value),
    top_p: Number(page.sliders.top_p.value),
    repetition_penalty: Number(page.sliders.repetition_penalty.value),
  };
}

function setBusy(isBusy) {
  setDisabled(page.sendButton, isBusy || !modelReady);
  setDisabled(page.messageInput, isBusy || !modelReady);
  page.stopButton.hidden = !isBusy;
  setDisabled(page.clearButton, isBusy);
  if (!isBusy && modelReady) page.messageInput.focus();
}

function showLoadProgress(data) {
  if (data.status === "progress" && data.total) {
    fileProgress.set(data.file, { loaded: data.loaded, total: data.total });
    let loaded = 0;
    let total = 0;
    for (const entry of fileProgress.values()) { loaded += entry.loaded; total += entry.total; }
    page.loadStatus.textContent = `Downloading model: ${(loaded / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB`;
  }
}

function finishReply() {
  if (!activeReply) return;
  const { bubble, text, cursor } = activeReply;
  cursor.remove();
  if (text) {
    history.push({ role: "assistant", content: text });
  } else {
    showNoReply(bubble);
    history.pop();  // Drop the unanswered user turn so roles keep alternating.
  }
  activeReply = null;
  setBusy(false);
}

worker.addEventListener("message", (event) => {
  const message = event.data;
  if (message.type === "progress") {
    showLoadProgress(message.data);
  } else if (message.type === "ready") {
    modelReady = true;
    const backendName = message.backend === "webgpu" ? "WebGPU" : "WebAssembly";
    page.loadStatus.textContent = `Model loaded (${MODEL_REPO}, ${backendName}). Replies are generated on your device.`;
    setBusy(false);
  } else if (message.type === "token" && activeReply) {
    activeReply.text += message.text;
    renderReply(activeReply.bubble, activeReply.text, activeReply.cursor);
    activeReply.bubble.scrollIntoView({ block: "end" });
  } else if (message.type === "done") {
    finishReply();
  } else if (message.type === "error") {
    if (activeReply) {
      showReplyError(activeReply.bubble, message.message);
      history.pop();
      activeReply = null;
      setBusy(false);
    } else {
      showLoadError(page.loadStatus, `Could not load ${MODEL_REPO}: ${message.message}`);
    }
  }
});

function sendMessage(text) {
  if (!modelReady || activeReply) return;
  history.push({ role: "user", content: text });
  addMessage("user", text);
  const bubble = addMessage("assistant", "");
  activeReply = { bubble, text: "", cursor: typingCursor() };
  bubble.append(activeReply.cursor);
  setBusy(true);
  worker.postMessage({ type: "generate", messages: history.slice(), settings: readSettings() });
}

page.composer.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = page.messageInput.value.trim();
  if (!text) return;
  page.messageInput.value = "";
  page.messageInput.style.height = "auto";
  sendMessage(text);
});

page.messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    page.composer.requestSubmit();
  }
});

page.messageInput.addEventListener("input", () => {
  page.messageInput.style.height = "auto";
  page.messageInput.style.height = `${page.messageInput.scrollHeight}px`;
});

page.stopButton.addEventListener("click", () => worker.postMessage({ type: "stop" }));

page.clearButton.addEventListener("click", () => {
  history.length = 0;
  for (const row of [...page.conversation.children]) {
    if (row !== page.emptyState) row.remove();
  }
  page.emptyState.hidden = false;
});

page.settingsToggle.addEventListener("click", () => {
  page.settingsPanel.hidden = !page.settingsPanel.hidden;
  page.settingsToggle.setAttribute("aria-expanded", String(!page.settingsPanel.hidden));
});

for (const button of page.exampleButtons) {
  button.addEventListener("click", () => sendMessage(button.textContent));
}

setBusy(false);
// ?device=wasm forces the int8 WebAssembly build (e.g. to compare speed or work around a GPU driver bug).
const preferredDevice = new URLSearchParams(location.search).get("device");
worker.postMessage({ type: "load", modelRepo: MODEL_REPO, device: preferredDevice });
