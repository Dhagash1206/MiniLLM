// The chat page's look, applied from JavaScript. Colours follow the visitor's light or dark setting, live.

const PALETTES = {
  light: {
    background: "#f7f7f5",
    surface: "#ffffff",
    text: "#1d1d1b",
    muted: "#6b6b66",
    border: "#e2e2dc",
    accent: "#2f5bd3",
    "accent-text": "#ffffff",
    "user-bubble": "#e8eefc",
    "code-background": "#f0f0ec",
    error: "#b42318",
  },
  dark: {
    background: "#161615",
    surface: "#1f1f1d",
    text: "#ecece8",
    muted: "#a2a29a",
    border: "#34342f",
    accent: "#7a9bff",
    "accent-text": "#0e1530",
    "user-bubble": "#26304a",
    "code-background": "#2a2a27",
    error: "#ff8a80",
  },
};
const MONOSPACE = "ui-monospace, SFMono-Regular, Menlo, monospace";
const COLUMN = { width: "100%", maxWidth: "820px", margin: "0 auto", paddingLeft: "16px", paddingRight: "16px" };

const darkScheme = matchMedia("(prefers-color-scheme: dark)");
const narrowScreen = matchMedia("(max-width: 520px)");

// Later objects in a list override earlier ones, so a shorthand ("margin") must come before its longhands.
export const styles = {
  base: { boxSizing: "border-box" },
  body: {
    margin: "0",
    minHeight: "100vh",
    display: "flex",
    flexDirection: "column",
    background: "var(--background)",
    color: "var(--text)",
    font: '15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif',
  },
  topBar: {
    ...COLUMN,
    display: "flex",
    alignItems: "flex-start",
    justifyContent: "space-between",
    gap: "12px",
    paddingTop: "20px",
  },
  title: { margin: "0", fontSize: "20px" },
  subtitle: { margin: "2px 0 0", color: "var(--muted)", fontSize: "13px" },
  button: {
    font: "inherit",
    borderRadius: "8px",
    border: "1px solid var(--accent)",
    background: "var(--accent)",
    color: "var(--accent-text)",
    padding: "8px 14px",
    cursor: "pointer",
  },
  ghostButton: { background: "transparent", color: "var(--text)", borderColor: "var(--border)" },
  exampleButton: { background: "var(--surface)", color: "var(--text)", borderColor: "var(--border)", textAlign: "left" },
  disabledButton: { opacity: "0.5", cursor: "default" },
  enabledButton: { opacity: "", cursor: "pointer" },
  focusRing: { outline: "2px solid var(--accent)", outlineOffset: "1px" },
  noFocusRing: { outline: "", outlineOffset: "" },
  settings: {
    ...COLUMN,
    marginTop: "12px",
    paddingTop: "12px",
    paddingBottom: "12px",
    background: "var(--surface)",
    border: "1px solid var(--border)",
    borderRadius: "10px",
  },
  settingsLabel: { display: "block", fontSize: "13px", color: "var(--muted)" },
  textarea: {
    font: "inherit",
    color: "var(--text)",
    background: "var(--surface)",
    border: "1px solid var(--border)",
    borderRadius: "8px",
    padding: "8px 10px",
    resize: "none",
  },
  systemPrompt: { width: "100%", marginTop: "4px" },
  sliderGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))",
    gap: "10px 16px",
    marginTop: "10px",
  },
  slider: { width: "100%" },
  sliderValue: { color: "var(--text)", fontVariantNumeric: "tabular-nums", cssFloat: "right" },
  loadStatus: {
    maxWidth: "820px",
    width: "100%",
    margin: "8px auto 0",
    padding: "0 16px",
    color: "var(--muted)",
    fontSize: "13px",
  },
  loadError: { color: "var(--error)" },
  conversation: { ...COLUMN, flex: "1", paddingTop: "16px", paddingBottom: "16px" },
  emptyState: { color: "var(--muted)", textAlign: "center", marginTop: "10vh" },
  examples: { display: "flex", flexWrap: "wrap", gap: "8px", justifyContent: "center" },
  note: { fontSize: "13px", marginTop: "18px" },
  message: { margin: "14px 0", display: "flex" },
  userMessage: { justifyContent: "flex-end" },
  bubble: {
    maxWidth: "100%",
    overflowWrap: "anywhere",
    padding: "10px 14px",
    borderRadius: "12px",
    background: "var(--surface)",
    border: "1px solid var(--border)",
    whiteSpace: "pre-wrap",
  },
  userBubble: { background: "var(--user-bubble)", borderColor: "transparent", maxWidth: "85%" },
  errorBubble: { color: "var(--error)", borderColor: "var(--error)" },
  codeBlock: {
    margin: "8px 0",
    padding: "10px 12px",
    background: "var(--code-background)",
    borderRadius: "8px",
    overflowX: "auto",
    whiteSpace: "pre",
    font: `13px/1.5 ${MONOSPACE}`,
  },
  code: { fontFamily: MONOSPACE, fontSize: "13px" },
  status: { color: "var(--muted)", fontSize: "13px" },
  composer: {
    ...COLUMN,
    position: "sticky",
    bottom: "0",
    display: "flex",
    gap: "8px",
    paddingTop: "12px",
    paddingBottom: "16px",
    background: "var(--background)",
  },
  messageInput: { flex: "1", minWidth: "0", maxHeight: "200px" },
};

// A 1 s cycle with two steps on each half: the cursor fades 1 -> 0.5 -> 0 -> 0.5.
const CURSOR_BLINK = [{ opacity: 1, easing: "steps(2)" }, { opacity: 0, offset: 0.5, easing: "steps(2)" }, { opacity: 1 }];

export function applyStyle(element, ...styleObjects) {
  for (const style of styleObjects) Object.assign(element.style, style);
  return element;
}

function applyPalette() {
  const scheme = darkScheme.matches ? "dark" : "light";
  const rootStyle = document.documentElement.style;
  for (const [name, value] of Object.entries(PALETTES[scheme])) rootStyle.setProperty(`--${name}`, value);
  rootStyle.colorScheme = scheme;
}

export function styleDocument() {
  applyPalette();
  darkScheme.addEventListener("change", applyPalette);
  applyStyle(document.documentElement, styles.base);
  applyStyle(document.body, styles.base, styles.body);
}

/** Text areas get the accent outline on any focus; buttons and sliders only on keyboard focus. */
export function addFocusRing(element) {
  const ringSelector = element.tagName === "TEXTAREA" ? ":focus" : ":focus-visible";
  const update = () => applyStyle(element, element.matches(ringSelector) ? styles.focusRing : styles.noFocusRing);
  // A key press can turn on :focus-visible for an element that was focused by mouse or script.
  for (const type of ["focus", "blur", "keydown", "keyup"]) element.addEventListener(type, update);
}

export function hideWhenNarrow(element) {
  const update = () => {
    element.style.display = narrowScreen.matches ? "none" : "";
  };
  update();
  narrowScreen.addEventListener("change", update);
}

export function setDisabled(element, disabled) {
  element.disabled = disabled;
  if (element.tagName === "BUTTON") applyStyle(element, disabled ? styles.disabledButton : styles.enabledButton);
}

export function blink(element) {
  element.animate(CURSOR_BLINK, { duration: 1000, iterations: Infinity });
  return element;
}
