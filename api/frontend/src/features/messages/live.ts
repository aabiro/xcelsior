"use client";

import { useEffect, useRef } from "react";
import { subscribeStream } from "@/lib/event-bus";
import { DM_EVENTS, type DmEventType } from "@/lib/messages-api";

/**
 * Live direct-message events from `GET /api/stream`, on the tab's one shared
 * connection (`@/lib/event-bus`) that the rest of the dashboard also uses.
 *
 * The API sends these as named SSE events (`event: dm.message`), and delivers
 * a `dm.*` event only to the two people it names.
 */
export type DmListener = (type: DmEventType, data: Record<string, unknown>) => void;

/** Listen for `dm.message` and `dm.read`; returns the unsubscribe. */
export function subscribeMessageEvents(listener: DmListener): () => void {
  return subscribeStream(Object.values(DM_EVENTS), (type, data) => listener(type as DmEventType, data));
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
