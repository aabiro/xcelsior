"use client";

import { useEffect, useSyncExternalStore } from "react";
import { messagesApi, type UnreadCount } from "@/lib/messages-api";
import { subscribeMessageEvents } from "@/features/messages/live";

/**
 * The unread count behind the sidebar badge, shared by every component that
 * shows it. Read from `GET /api/messages/unread-count` on first use and again
 * whenever a `dm.message` or `dm.read` event arrives (another tab reading a
 * conversation lowers it here too).
 */
let current: UnreadCount | null = null;
let inflight: Promise<void> | null = null;
let again = false;
const subscribers = new Set<() => void>();

function emit() {
  for (const notify of Array.from(subscribers)) notify();
}

/** Read the count again. Calls made while one is in flight collapse into one more read. */
export function refreshUnread(): Promise<void> {
  if (inflight) {
    again = true;
    return inflight;
  }
  inflight = messagesApi
    .unreadCount()
    .then((count) => {
      current = count;
      emit();
    })
    .catch(() => {
      // keep the last known count; the badge is a hint, not a record
    })
    .finally(() => {
      inflight = null;
      if (again) {
        again = false;
        void refreshUnread();
      }
    });
  return inflight;
}

function subscribe(notify: () => void) {
  subscribers.add(notify);
  return () => {
    subscribers.delete(notify);
  };
}

/** The current unread count (null until first read), kept fresh while mounted. */
export function useUnreadMessages(enabled = true): UnreadCount | null {
  const count = useSyncExternalStore(
    subscribe,
    () => current,
    () => null,
  );
  useEffect(() => {
    if (!enabled) return;
    void refreshUnread();
    return subscribeMessageEvents(() => void refreshUnread());
  }, [enabled]);
  return enabled ? count : null;
}
