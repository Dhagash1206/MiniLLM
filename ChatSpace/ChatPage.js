// Builds the chat page with DOM calls; ChatClient.js connects it to the model worker.
import { addFocusRing, applyStyle, blink, hideWhenNarrow, styleDocument, styles } from "./ChatStyles.js";

const EXAMPLE_PROMPTS = [
  "Write a Python function that reverses a linked list.",
  "Write a SQL query to count orders per customer.",
  "Explain recursion to a beginner.",
];
const FOCUSABLE_TAGS = new Set(["button", "input", "textarea"]);

/** make("button", { type: "button", textContent: "Send", style: [styles.button] }, ...children) */
export function make(tag, { style = [], ...properties } = {}, ...children) {
  const element = document.createElement(tag);
  applyStyle(element, styles.base, ...[style].flat());
  // In key order: an input's type, min, max and step must be set before its value.
  for (const [name, value] of Object.entries(properties)) {
    if (name.startsWith("aria-") || name === "role") element.setAttribute(name, value);
    else element[name] = value;
  }
  element.append(...children);
  if (FOCUSABLE_TAGS.has(tag)) addFocusRing(element);
  return element;
}

function slider(id, label, range) {
  const output = make("output", { id: `${id}-value`, textContent: range.value, style: styles.sliderValue });
  const input = make("input", { id, type: "range", ...range, style: styles.slider });
  input.addEventListener("input", () => {
    output.textContent = input.value;
  });
  return { input, label: make("label", { style: styles.settingsLabel }, `${label} `, output, input) };
}

/** Creates the whole page in <body> and returns the elements ChatClient.js works with. */
export function buildPage() {
  document.documentElement.lang = "en";
  document.title = "minillm chat";
  document.head.append(Object.assign(document.createElement("meta"), {
    name: "viewport",
    content: "width=device-width, initial-scale=1",
  }));
  styleDocument();

  const settingsToggle = make("button", {
    id: "settings-toggle",
    type: "button",
    textContent: "Settings",
    "aria-expanded": "false",
    "aria-controls": "settings-panel",
    style: [styles.button, styles.ghostButton],
  });
  const header = make(
    "header",
    { style: styles.topBar },
    make(
      "div",
      {},
      make("h1", { textContent: "minillm-125m", style: styles.title }),
      make("p", {
        textContent: "A ~110M-parameter English + code model trained from scratch on free GPUs. Runs entirely in your browser.",
        style: styles.subtitle,
      }),
    ),
    settingsToggle,
  );

  const systemPrompt = make("textarea", {
    id: "system-prompt",
    rows: 2,
    placeholder: "Optional, e.g. You are a concise coding assistant.",
    style: [styles.textarea, styles.systemPrompt],
  });
  const sliders = {
    max_new_tokens: slider("max-new-tokens", "Max new tokens", { min: "16", max: "512", step: "16", value: "256" }),
    temperature: slider("temperature", "Temperature", { min: "0", max: "1.5", step: "0.05", value: "0.7" }),
    top_p: slider("top-p", "Top-p", { min: "0.1", max: "1", step: "0.05", value: "0.9" }),
    repetition_penalty: slider("repetition-penalty", "Repetition penalty", { min: "1", max: "1.5", step: "0.05", value: "1.1" }),
  };
  const settingsPanel = make(
    "section",
    { id: "settings-panel", hidden: true, style: styles.settings },
    make("label", { style: styles.settingsLabel }, "System prompt", systemPrompt),
    make("div", { style: styles.sliderGrid }, ...Object.values(sliders).map((entry) => entry.label)),
  );

  const loadStatus = make("p", { id: "load-status", role: "status", textContent: "Loading model...", style: styles.loadStatus });

  const exampleButtons = EXAMPLE_PROMPTS.map((prompt) =>
    make("button", { type: "button", textContent: prompt, style: [styles.button, styles.exampleButton] }),
  );
  const emptyState = make(
    "div",
    { id: "empty-state", style: styles.emptyState },
    make("p", { textContent: "Try one of these:" }),
    make("div", { style: styles.examples }, ...exampleButtons),
    make("p", {
      textContent: "Small model: good at short snippets, often wrong on anything that needs real reasoning.",
      style: styles.note,
    }),
  );
  const conversation = make("main", { id: "conversation", "aria-live": "polite", style: styles.conversation }, emptyState);

  const messageInput = make("textarea", {
    id: "message-input",
    rows: 1,
    placeholder: "Ask about code or anything else...",
    required: true,
    style: [styles.textarea, styles.messageInput],
  });
  const sendButton = make("button", { id: "send-button", type: "submit", textContent: "Send", style: styles.button });
  const stopButton = make("button", {
    id: "stop-button",
    type: "button",
    textContent: "Stop",
    hidden: true,
    style: [styles.button, styles.ghostButton],
  });
  const clearButton = make("button", {
    id: "clear-button",
    type: "button",
    textContent: "Clear",
    title: "Clear conversation",
    style: [styles.button, styles.ghostButton],
  });
  hideWhenNarrow(clearButton);
  const composer = make("form", { id: "composer", style: styles.composer }, messageInput, sendButton, stopButton, clearButton);

  document.body.append(header, settingsPanel, loadStatus, conversation, composer);
  return {
    settingsToggle,
    settingsPanel,
    systemPrompt,
    sliders: Object.fromEntries(Object.entries(sliders).map(([name, entry]) => [name, entry.input])),
    loadStatus,
    conversation,
    emptyState,
    exampleButtons,
    composer,
    messageInput,
    sendButton,
    stopButton,
    clearButton,
  };
}

/** Appends a chat row and returns its bubble, which a streaming reply re-renders in place. */
export function appendMessage(conversation, role) {
  const isUser = role === "user";
  const bubble = make("div", { style: [styles.bubble, isUser ? styles.userBubble : {}] });
  conversation.append(make("div", { style: [styles.message, isUser ? styles.userMessage : {}] }, bubble));
  return bubble;
}

/** ``` fenced blocks become code blocks and `inline` spans code; everything else stays plain text. */
export function renderReply(bubble, text, cursor = null) {
  const nodes = [];
  text.split("```").forEach((part, index) => {
    if (index % 2 === 1) {
      const code = part.replace(/^[\w+-]*\n/, "");
      nodes.push(make("pre", { style: styles.codeBlock }, make("code", { textContent: code, style: styles.code })));
      return;
    }
    let plainStart = 0;
    for (const match of part.matchAll(/`([^`\n]+)`/g)) {
      nodes.push(part.slice(plainStart, match.index), make("code", { textContent: match[1], style: styles.code }));
      plainStart = match.index + match[0].length;
    }
    nodes.push(part.slice(plainStart));
  });
  bubble.replaceChildren(...nodes.filter((node) => node !== ""), ...(cursor ? [cursor] : []));
}

/** The blinking cursor shown at the end of a reply while it streams. */
export function typingCursor() {
  return blink(make("span", { textContent: "▍", "aria-hidden": "true" }));
}

export function showNoReply(bubble) {
  bubble.replaceChildren(make("span", { textContent: "(no reply)", style: styles.status }));
}

export function showReplyError(bubble, message) {
  applyStyle(bubble, styles.errorBubble);
  bubble.textContent = `Error: ${message}`;
}

export function showLoadError(loadStatus, message) {
  applyStyle(loadStatus, styles.loadError);
  loadStatus.textContent = message;
}
