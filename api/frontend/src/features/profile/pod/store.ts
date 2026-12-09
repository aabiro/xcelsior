"use client";

/**
 * One live copy of a profile's pod, shared by the rack and the GPUs section so
 * the page polls `/api/profiles/{handle}/pod` once. It reads again every 15
 * seconds while the tab is visible and at once when the tab comes back; there
 * is no stream. A write the page makes (a rack move, a pause) replaces the
 * copy straight away, and a read that started before that write is dropped,
 * so a slow poll never undoes what the owner just did.
 */
import { useCallback, useSyncExternalStore } from "react";
import { profileApi, type Pod } from "@/lib/profile-api";

export const POLL_MS = 15_000;

export interface PodSnapshot {
  pod: Pod | null;
  failed: boolean;
}

interface Entry {
  snap: PodSnapshot;
  listeners: Set<() => void>;
  timer: ReturnType<typeof setInterval> | null;
  inflight: boolean;
  /** The newest read started; an older one that lands late is dropped. */
  reads: number;
  /** Bumped by every local write; a read that started under an older one is stale. */
  writes: number;
  onVisible: (() => void) | null;
}

const EMPTY: PodSnapshot = { pod: null, failed: false };
const entries = new Map<string, Entry>();

function entryOf(handle: string): Entry {
  let e = entries.get(handle);
  if (!e) {
    e = { snap: EMPTY, listeners: new Set(), timer: null, inflight: false, reads: 0, writes: 0, onVisible: null };
    entries.set(handle, e);
  }
  return e;
}

function emit(e: Entry, snap: PodSnapshot) {
  e.snap = snap;
  e.listeners.forEach((listener) => listener());
}

/**
 * Read the pod now. A poll skips while a read is out; `force` (after the
 * page's own write) starts a fresh one that wins over any read before it.
 */
export function loadPod(handle: string, force = false): Promise<void> {
  const e = entryOf(handle);
  if (e.inflight && !force) return Promise.resolve();
  e.inflight = true;
  const read = ++e.reads;
  const startedAt = e.writes;
  const current = () => read === e.reads && e.writes === startedAt;
  return profileApi.pod(handle).then(
    (pod) => {
      if (read === e.reads) e.inflight = false;
      if (current()) emit(e, { pod, failed: false });
    },
    () => {
      if (read === e.reads) e.inflight = false;
      if (current() && !e.snap.pod) emit(e, { pod: null, failed: true });
    },
  );
}

/** Replace the pod with what the page knows now (an optimistic move, or the server's answer to it). */
export function writePod(handle: string, pod: Pod) {
  const e = entryOf(handle);
  e.writes += 1;
  emit(e, { pod, failed: false });
}

function subscribe(handle: string, listener: () => void): () => void {
  const e = entryOf(handle);
  e.listeners.add(listener);
  if (e.listeners.size === 1) {
    if (!e.snap.pod) void loadPod(handle);
    e.timer = setInterval(() => {
      if (typeof document === "undefined" || document.visibilityState === "visible") void loadPod(handle);
    }, POLL_MS);
    e.onVisible = () => {
      if (document.visibilityState === "visible") void loadPod(handle);
    };
    document.addEventListener("visibilitychange", e.onVisible);
  }
  return () => {
    e.listeners.delete(listener);
    if (!e.listeners.size) {
      if (e.timer) clearInterval(e.timer);
      e.timer = null;
      if (e.onVisible) document.removeEventListener("visibilitychange", e.onVisible);
      e.onVisible = null;
    }
  };
}

/** The live pod for `handle`, with a way to read it again and to write it. */
export function useLivePod(handle: string): PodSnapshot & { reload: () => Promise<void>; write: (pod: Pod) => void } {
  const sub = useCallback((listener: () => void) => subscribe(handle, listener), [handle]);
  const snap = useSyncExternalStore(
    sub,
    () => entryOf(handle).snap,
    () => EMPTY,
  );
  const reload = useCallback(() => loadPod(handle, true), [handle]);
  const write = useCallback((pod: Pod) => writePod(handle, pod), [handle]);
  return { ...snap, reload, write };
}
