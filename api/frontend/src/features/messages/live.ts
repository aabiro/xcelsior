"use client";

import { useEffect, useRef } from "react";
import { createEventSource, isEventStreamAvailable } from "@/lib/api";
import { DM_EVENTS, type DmEventType } from "@/lib/messages-api";

/**
 * Live direct-message events from `GET /api/stream`, shared by every listener
 * on the page (the nav badge, the inbox and the open thread use one
 * connection).
 *
 * The API sends these as named SSE events (`event: dm.message`). An
 * EventSource hands a named event only to `addEventListener(name)`, never to
 * `onmessage`, so they are subscribed by name here; `useEventStream` listens
 * on `onmessage` alone and does not receive them. The server delivers a
 * `dm.*` event only to the two people it names.
 */
export type DmListener = (type: DmEventType, data: Record<string, unknown>) => void;

const MAX_DELAY_MS = 30_000;
const listeners = new Set<DmListener>();
let source: EventSource | null = null;
let timer: ReturnType<typeof setTimeout> | undefined;
let retries = 0;
let starting = false;

function dispatch(type: DmEventType, event: MessageEvent) {
  let data: Record<string, unknown>;
  try {
    data = JSON.parse(event.data) as Record<string, unknown>;
  } catch {
    return;
  }
  for (const listener of Array.from(listeners)) {
    try {
      listener(type, data);
    } catch {
      // one listener's failure must not starve the others
    }
  }
}

function close() {
  if (timer) clearTimeout(timer);
  timer = undefined;
  if (source) {
    source.onerror = null;
    source.close();
  }
  source = null;
}

function connect() {
  if (listeners.size === 0 || source) return;
  const es = createEventSource("/api/stream");
  source = es;
  for (const type of Object.values(DM_EVENTS)) {
    es.addEventListener(type, (e) => dispatch(type, e as MessageEvent));
  }
  es.onopen = () => {
    retries = 0;
  };
  es.onerror = () => {
    close();
    if (listeners.size === 0 || retries >= 20) return;
    const delay = Math.min(1000 * 2 ** retries, MAX_DELAY_MS);
    retries += 1;
    timer = setTimeout(connect, delay);
  };
}

async function start() {
  if (starting || source || typeof window === "undefined" || typeof EventSource === "undefined") return;
  starting = true;
  try {
    if (await isEventStreamAvailable()) connect();
  } catch {
    // no live updates; the pages still load and send
  } finally {
    starting = false;
  }
}

/** Listen for `dm.message` and `dm.read`; returns the unsubscribe. */
export function subscribeMessageEvents(listener: DmListener): () => void {
  listeners.add(listener);
  void start();
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0) close();
  };
}

/** `subscribeMessageEvents` for a component; the latest `onEvent` is always the one called. */
export function useMessageEvents(onEvent: DmListener, enabled = true): void {
  const ref = useRef(onEvent);
  useEffect(() => {
    ref.current = onEvent;
  });
  useEffect(() => {
    if (!enabled) return;
    return subscribeMessageEvents((type, data) => ref.current(type, data));
  }, [enabled]);
}
