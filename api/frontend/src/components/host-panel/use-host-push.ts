"use client";

/**
 * The owner's machines announce new log lines on the dashboard's one live
 * connection (`GET /api/stream`, event `host_event`). A page that hears one
 * reads its lines, its panel and its counts at once; its own timers become a
 * fallback for a dropped connection.
 */
import { useEffect, useRef } from "react";
import { useEventStream, type ConnectionStatus } from "@/hooks/useEventStream";
import { HOST_STREAM_EVENT, readHostPush, type HostPush } from "@/lib/host-panel";

const TYPES = [HOST_STREAM_EVENT];

export function useHostPush(onPush: (push: HostPush) => void, enabled = true): { status: ConnectionStatus } {
  const ref = useRef(onPush);
  useEffect(() => {
    ref.current = onPush;
  });
  return useEventStream({
    eventTypes: TYPES,
    enabled,
    onEvent: (_type, data) => {
      const push = readHostPush(data);
      if (push) ref.current(push);
    },
  });
}

/**
 * Run `fn` at once, and at most once per `ms` after that: a burst of pushes
 * (a check's lines arrive together) becomes one read now and one at the end.
 */
export function throttle(fn: () => void, ms: number): { call: () => void; cancel: () => void } {
  let last = 0;
  let timer: ReturnType<typeof setTimeout> | null = null;
  const run = () => {
    timer = null;
    last = Date.now();
    fn();
  };
  return {
    call() {
      const wait = last + ms - Date.now();
      if (wait <= 0 && !timer) run();
      else if (!timer) timer = setTimeout(run, Math.max(0, wait));
    },
    cancel() {
      if (timer) clearTimeout(timer);
      timer = null;
    },
  };
}
