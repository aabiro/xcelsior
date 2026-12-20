"use client";

/**
 * One read of GET /api/host-panel/summary per tab, shared by every reader:
 * the sidebar widget, the Xcel AI alert, the overview's counts. It runs only
 * while something that hosts is mounted: the moment one of the account's
 * machines announces a line that changes its state (the dashboard's live
 * connection), every 60 s while the tab is visible in case that connection
 * dropped, and again the moment the tab comes back.
 */
import { useEffect, useSyncExternalStore } from "react";
import { subscribeStream } from "@/lib/event-bus";
import { HOST_STREAM_EVENT, changesPanel, fetchHostPanelSummary, readHostPush, type HostSummary } from "@/lib/host-panel";
import { throttle } from "./use-host-push";

const POLL_MS = 60_000;
const PUSH_THROTTLE_MS = 600;

interface State {
  summary: HostSummary | null;
  error: boolean;
  loaded: boolean;
}

let state: State = { summary: null, error: false, loaded: false };
let lang: string | undefined;
const listeners = new Set<() => void>();
let readers = 0;
let timer: ReturnType<typeof setInterval> | null = null;
let inflight: Promise<void> | null = null;
let unsubscribe: (() => void) | null = null;
const refreshSoon = throttle(() => void refreshHostSummary(), PUSH_THROTTLE_MS);

function emit(next: State) {
  state = next;
  for (const listener of listeners) listener();
}

/** Fetch now (after an action on the panel, or on a new language). */
export function refreshHostSummary(): Promise<void> {
  if (inflight) return inflight;
  inflight = fetchHostPanelSummary(lang)
    .then((summary) => emit({ summary, error: false, loaded: true }))
    .catch(() => emit({ ...state, error: true, loaded: true }))
    .finally(() => {
      inflight = null;
    });
  return inflight;
}

function onVisible() {
  if (document.visibilityState === "visible") void refreshHostSummary();
}

function start() {
  if (timer) return;
  void refreshHostSummary();
  timer = setInterval(() => {
    if (document.visibilityState === "visible") void refreshHostSummary();
  }, POLL_MS);
  document.addEventListener("visibilitychange", onVisible);
  unsubscribe = subscribeStream([HOST_STREAM_EVENT], (_type, data) => {
    const push = readHostPush(data);
    if (push && changesPanel(push)) refreshSoon.call();
  });
}

function stop() {
  if (timer) clearInterval(timer);
  timer = null;
  document.removeEventListener("visibilitychange", onVisible);
  unsubscribe?.();
  unsubscribe = null;
  refreshSoon.cancel();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

const getSnapshot = () => state;
const serverSnapshot: State = { summary: null, error: false, loaded: false };

/** For tests: forget the shared state and timers. */
export function resetHostSummaryForTests() {
  stop();
  readers = 0;
  inflight = null;
  state = { summary: null, error: false, loaded: false };
}

export function useHostSummary({ enabled, locale }: { enabled: boolean; locale?: string }): State {
  const snapshot = useSyncExternalStore(subscribe, getSnapshot, () => serverSnapshot);
  useEffect(() => {
    if (!enabled) return;
    const changed = lang !== locale;
    lang = locale;
    readers += 1;
    start();
    if (changed && readers > 1) void refreshHostSummary();
    return () => {
      readers -= 1;
      if (readers <= 0) {
        readers = 0;
        stop();
      }
    };
  }, [enabled, locale]);
  return enabled ? snapshot : serverSnapshot;
}
