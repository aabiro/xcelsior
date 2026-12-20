/**
 * Opening Xcel AI with a question already typed, never sent.
 *
 * A host alert (the word bubble beside the sparkle button, an issue card)
 * hands the chat the question to ask; the person reads it, edits it if they
 * like, and presses send. The chat panel opens only because they clicked.
 *
 * The prompt waits here (and in sessionStorage, for the full-page chat after
 * a navigation) until a chat input takes it.
 */

export const AI_PREFILL_EVENT = "xcelsior-ai-prefill";
const STORAGE_KEY = "xcelsior-ai-prefill";
const TOPIC_KEY = "xcelsior-ai-prefill-topic";

let pending: string | null = null;
let pendingTopic: string | null = null;

function clean(prompt: string): string {
  return prompt.replace(/\s+/g, " ").trim().slice(0, 1000);
}

/**
 * Keep a prompt for the next chat input that mounts or is listening, and the
 * problem it is about in one to four words ("GPU offline"), which the chat
 * shows above the conversation while the person decides to send it.
 */
export function setAiPrefill(prompt: string, topic?: string | null): void {
  const text = clean(prompt);
  if (!text) return;
  pending = text;
  pendingTopic = topic ? clean(topic).slice(0, 80) : null;
  try {
    sessionStorage.setItem(STORAGE_KEY, text);
    if (pendingTopic) sessionStorage.setItem(TOPIC_KEY, pendingTopic);
    else sessionStorage.removeItem(TOPIC_KEY);
  } catch {
    /* private mode: the in-memory copy still reaches the panel */
  }
}

/** The waiting prompt's topic, once; read it before {@link takeAiPrefill}. */
export function takeAiPrefillTopic(): string | null {
  let topic = pendingTopic;
  pendingTopic = null;
  try {
    topic = topic ?? sessionStorage.getItem(TOPIC_KEY);
    sessionStorage.removeItem(TOPIC_KEY);
  } catch {
    /* ignore */
  }
  return topic || null;
}

/** The waiting prompt, once: the input that takes it clears it. */
export function takeAiPrefill(): string | null {
  let text = pending;
  pending = null;
  try {
    text = text ?? sessionStorage.getItem(STORAGE_KEY);
    sessionStorage.removeItem(STORAGE_KEY);
  } catch {
    /* ignore */
  }
  return text ? clean(text) : null;
}

/**
 * Open the side panel with `prompt` typed in. Called only from a click.
 * The panel listens for the open event (dashboard-shell.tsx); an open panel
 * listens for the prefill event and replaces what is in its input.
 */
export function openAiWithPrompt(prompt: string, topic?: string | null): void {
  setAiPrefill(prompt, topic);
  window.dispatchEvent(new CustomEvent("xcelsior-open-ai-panel"));
  window.dispatchEvent(new CustomEvent(AI_PREFILL_EVENT));
}
