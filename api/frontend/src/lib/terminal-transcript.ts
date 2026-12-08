/**
 * What the web terminal showed, kept in this browser after the console is gone.
 *
 * When an instance stops, its terminal disconnects and its screen is lost, and
 * the instance log holds only the container's own output, not the session.
 * Terminal output is kept here as plain text (escape codes removed), per
 * instance, up to MAX_CHARS, so the Logs window can show, copy and download it.
 */
const MAX_CHARS = 200_000;
const SAVE_DELAY_MS = 1_000;

const key = (instanceId: string) => `xcelsior-terminal-transcript:${instanceId}`;
const decoders = new Map<string, TextDecoder>();
const pending = new Map<string, string>();
const timers = new Map<string, ReturnType<typeof setTimeout>>();

export function stripAnsi(text: string): string {
  return text
    .replace(/\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g, "") // OSC (titles, links)
    .replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, "") // CSI (colours, cursor moves)
    .replace(/\x1b[@-Z\\-_]/g, "") // other two-byte escapes
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "");
}

export function readTranscript(instanceId: string): string {
  try {
    return (localStorage.getItem(key(instanceId)) ?? "") + (pending.get(instanceId) ?? "");
  } catch {
    return pending.get(instanceId) ?? "";
  }
}

function save(instanceId: string) {
  timers.delete(instanceId);
  const add = pending.get(instanceId);
  if (!add) return;
  pending.delete(instanceId);
  try {
    const next = ((localStorage.getItem(key(instanceId)) ?? "") + add).slice(-MAX_CHARS);
    localStorage.setItem(key(instanceId), next);
  } catch {
    // Storage full or blocked: the live terminal still works; only the copy is lost.
  }
}

export function appendTranscript(instanceId: string, chunk: Uint8Array | string) {
  let decoder = decoders.get(instanceId);
  if (!decoder) {
    decoder = new TextDecoder();
    decoders.set(instanceId, decoder);
  }
  const text = typeof chunk === "string" ? chunk : decoder.decode(chunk, { stream: true });
  const clean = stripAnsi(text);
  if (!clean) return;
  pending.set(instanceId, (pending.get(instanceId) ?? "") + clean);
  if (!timers.has(instanceId)) timers.set(instanceId, setTimeout(() => save(instanceId), SAVE_DELAY_MS));
}

/** Writes what is pending now, e.g. when the terminal closes. */
export function flushTranscript(instanceId: string) {
  const timer = timers.get(instanceId);
  if (timer) clearTimeout(timer);
  save(instanceId);
}
