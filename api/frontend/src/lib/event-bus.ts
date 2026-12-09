"use client";

import { createEventSource, isEventStreamAvailable } from "@/lib/api";

/**
 * One live connection to `GET /api/stream` per tab, shared by every listener.
 *
 * The dashboard shell's notifications, the messages badge and each page used
 * to open their own EventSource, so a tab held three or more streams, and the
 * API re-checks the session on each one every two seconds. Every listener now
 * subscribes here instead: the connection opens with the first subscriber and
 * closes with the last.
 *
 * `/api/stream` names its events (`event: job_status`). A browser hands a named
 * event only to a listener registered for that name, so each subscriber's types
 * are registered by name; a named event's data is the payload itself. Unnamed
 * frames carry their type inside an envelope (`{event, data}`) and reach
 * `onmessage`.
 */

export type ConnectionStatus = "disconnected" | "connecting" | "connected" | "reconnecting";
export type StreamListener = (type: string, data: Record<string, unknown>) => void;
export type StatusListener = (status: ConnectionStatus) => void;

type Subscriber = {
  /** Types this subscriber hears; empty = every unnamed frame. */
  types: ReadonlySet<string>;
  listener: StreamListener;
  onStatus?: StatusListener;
};

const BASE_DELAY_MS = 1_000;
const MAX_DELAY_MS = 30_000;
const MAX_RETRIES = 20;
const STREAM_URL = "/api/stream";

const subscribers = new Set<Subscriber>();
let source: EventSource | null = null;
/** Names with a listener on the current `source`. */
let registered = new Set<string>();
let status: ConnectionStatus = "disconnected";
let lastEventId: string | null = null;
let retries = 0;
let timer: ReturnType<typeof setTimeout> | undefined;
let starting = false;

function setStatus(next: ConnectionStatus) {
  if (status === next) return;
  status = next;
  for (const sub of Array.from(subscribers)) {
    try {
      sub.onStatus?.(next);
    } catch {
      // one listener's failure must not starve the others
    }
  }
}

function deliver(type: string, data: Record<string, unknown>, named: boolean) {
  for (const sub of Array.from(subscribers)) {
    const hears = sub.types.has(type) || (!named && sub.types.size === 0);
    if (!hears) continue;
    try {
      sub.listener(type, data);
    } catch {
      // one listener's failure must not starve the others
    }
  }
}

function remember(event: MessageEvent) {
  if (event.lastEventId) lastEventId = event.lastEventId;
}

function register(type: string) {
  if (!source || type === "message" || registered.has(type)) return;
  registered.add(type);
  source.addEventListener(type, (raw) => {
    const event = raw as MessageEvent<string>;
    remember(event);
    let data: Record<string, unknown>;
    try {
      data = JSON.parse(event.data) as Record<string, unknown>;
    } catch {
      return;
    }
    deliver(type, data, true);
  });
}

function closeSource() {
  if (source) {
    source.onopen = null;
    source.onmessage = null;
    source.onerror = null;
    source.close();
  }
  source = null;
  registered = new Set();
}

function connect() {
  timer = undefined;
  if (subscribers.size === 0 || source) return;
  setStatus(retries > 0 ? "reconnecting" : "connecting");
  const url = lastEventId ? `${STREAM_URL}?last_event_id=${encodeURIComponent(lastEventId)}` : STREAM_URL;
  const es = createEventSource(url);
  source = es;
  es.onopen = () => {
    retries = 0;
    setStatus("connected");
  };
  es.onmessage = (event) => {
    remember(event);
    try {
      const msg = JSON.parse(event.data) as Record<string, unknown>;
      const type = String(msg.event || msg.type || "message");
      const data = (msg.data as Record<string, unknown> | undefined) || msg;
      deliver(type, data, false);
    } catch {
      // keepalives and malformed frames carry nothing to deliver
    }
  };
  es.onerror = () => {
    closeSource();
    if (subscribers.size === 0) return;
    if (retries < MAX_RETRIES) {
      const delay = Math.min(BASE_DELAY_MS * 2 ** retries, MAX_DELAY_MS);
      retries += 1;
      setStatus("reconnecting");
      timer = setTimeout(connect, delay);
    } else {
      setStatus("disconnected");
    }
  };
  for (const sub of subscribers) for (const type of sub.types) register(type);
}

async function start() {
  if (starting || source || timer) return;
  if (typeof window === "undefined") return;
  starting = true;
  try {
    if (await isEventStreamAvailable()) connect();
    else setStatus("disconnected");
  } catch {
    setStatus("disconnected");
  } finally {
    starting = false;
  }
}

function stop() {
  if (timer) clearTimeout(timer);
  timer = undefined;
  closeSource();
  retries = 0;
  // A later first subscriber starts live rather than replaying a stale gap.
  lastEventId = null;
  status = "disconnected";
}

/**
 * Hear `types` on the shared stream (empty = every unnamed frame). Returns the
 * unsubscribe; the connection closes when the last subscriber leaves.
 */
export function subscribeStream(
  types: Iterable<string>,
  listener: StreamListener,
  onStatus?: StatusListener,
): () => void {
  const sub: Subscriber = { types: new Set(types), listener, onStatus };
  subscribers.add(sub);
  onStatus?.(status);
  if (source) {
    for (const type of sub.types) register(type);
  } else {
    void start();
  }
  return () => {
    subscribers.delete(sub);
    if (subscribers.size === 0) stop();
  };
}
