"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import {
  fetchNotifications,
  fetchUnreadCount,
  markNotificationRead,
  markAllNotificationsRead,
  deleteNotification as apiDeleteNotification,
} from "@/lib/api";
import type { Notification } from "@/lib/api";
import { useEventStream } from "@/hooks/useEventStream";
import { HOST_STREAM_EVENT, readHostPush } from "@/lib/host-panel";
import { playXcelSound } from "@/lib/xcel-sound";

/** Notices with no live event of their own (an admin's, a ticket's) still arrive within this. */
const COUNT_POLL_MS = 60_000;

export interface UseNotificationsReturn {
  notifications: Notification[];
  unreadCount: number;
  loading: boolean;
  markRead: (id: string) => Promise<void>;
  markAllRead: () => Promise<void>;
  deleteNotification: (id: string) => Promise<void>;
  refresh: () => void;
}

/**
 * Hook that manages the user's notification state.
 * Polls unread count via SSE events and fetches the list on demand.
 */
export function useNotifications(): UseNotificationsReturn {
  const [notifications, setNotifications] = useState<Notification[]>([]);
  const [unreadCount, setUnreadCount] = useState(0);
  const [loading, setLoading] = useState(false);
  const hasFetched = useRef(false);
  // The count last read from the server; null until the first read, so the
  // notices waiting at sign-in do not chime.
  const known = useRef<number | null>(null);

  const noteCount = useCallback((count: number) => {
    if (known.current !== null && count > known.current) playXcelSound("notify");
    known.current = count;
    setUnreadCount(count);
  }, []);

  const refreshCount = useCallback(() => {
    fetchUnreadCount()
      .then((r) => noteCount(r.unread_count))
      .catch((e) => {
        // A poll cut off by leaving the page, or a network blip, keeps the last
        // count until the next poll; it is not worth a console error on every
        // quick navigation. Anything the server answered still logs.
        if (e instanceof TypeError || (e as { name?: string })?.name === "AbortError") return;
        console.error("Failed to fetch unread count", e);
      });
  }, [noteCount]);

  const refresh = useCallback(() => {
    setLoading(true);
    fetchNotifications(false, 50)
      .then((r) => {
        setNotifications(Array.isArray(r.notifications) ? r.notifications : []);
        noteCount(r.unread_count ?? 0);
      })
      .catch((e) => console.error("Failed to fetch notifications", e))
      .finally(() => setLoading(false));
  }, [noteCount]);

  // Initial load, just the count (lightweight)
  useEffect(() => {
    if (!hasFetched.current) {
      hasFetched.current = true;
      refreshCount();
    }
  }, [refreshCount]);

  useEffect(() => {
    const timer = setInterval(() => {
      if (document.visibilityState === "visible") refreshCount();
    }, COUNT_POLL_MS);
    return () => clearInterval(timer);
  }, [refreshCount]);

  // Live updates, bump unread count when relevant events arrive
  useEventStream({
    eventTypes: [
      "job_submitted", "job_status", "job_completed", "job_failed",
      "host_registered", "host_removed", HOST_STREAM_EVENT,
    ],
    onEvent: (type, data) => {
      // A machine's line is a notice only when it says one was sent.
      if (type === HOST_STREAM_EVENT && !readHostPush(data)?.kinds.includes("notice.sent")) return;
      refreshCount();
    },
  });

  const markRead = useCallback(async (id: string) => {
    await markNotificationRead(id);
    setNotifications((prev) =>
      prev.map((n) => (n.id === id ? { ...n, read: 1 } : n)),
    );
    setUnreadCount((c) => Math.max(0, c - 1));
    if (known.current !== null) known.current = Math.max(0, known.current - 1);
  }, []);

  const markAllRead = useCallback(async () => {
    await markAllNotificationsRead();
    setNotifications((prev) => prev.map((n) => ({ ...n, read: 1 })));
    setUnreadCount(0);
    known.current = 0;
  }, []);

  const deleteNotification = useCallback(async (id: string) => {
    await apiDeleteNotification(id);
    setNotifications((prev) => {
      const removed = prev.find((n) => n.id === id);
      if (removed && !removed.read) {
        setUnreadCount((c) => Math.max(0, c - 1));
        if (known.current !== null) known.current = Math.max(0, known.current - 1);
      }
      return prev.filter((n) => n.id !== id);
    });
  }, []);

  return { notifications, unreadCount, loading, markRead, markAllRead, deleteNotification, refresh };
}
