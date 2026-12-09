"use client";

import { useEffect, useRef, useState } from "react";
import { createEventSource, isEventStreamAvailable } from "@/lib/api";

// ── Types ─────────────────────────────────────────────────────────────

export type ConnectionStatus = "disconnected" | "connecting" | "connected" | "reconnecting";

export interface UseEventStreamOptions {
  /**
   * Event types to listen for (e.g. ["job_status", "job_submitted"]).
   *
   * `/api/stream` names every event (`event: job_status`), and a browser hands a
   * named event only to a listener registered for that name, so these names are
   * what the hook subscribes to. Empty = only unnamed events.
   */
  eventTypes?: string[];
  /** Called for each matching event. */
  onEvent?: (eventType: string, data: Record<string, unknown>) => void;
  /** Disable connection. */
  enabled?: boolean;
}

const MAX_RECONNECT_DELAY = 30_000;
const BASE_DELAY = 1_000;

/**
 * Subscribe to the platform-wide `/api/stream` SSE bus.
 *
 * Returns connection status and a manual `refresh` noop (for symmetry with WS hook).
 * Multiple components mounting this hook each open their own EventSource; for
 * heavy pages consider lifting to a shared context.
 */
export function useEventStream(options: UseEventStreamOptions = {}): {
  status: ConnectionStatus;
} {
  const { enabled = true } = options;
  // Named listeners are registered at connect time, so a changed list reconnects.
  const typesKey = (options.eventTypes ?? []).join("\n");
  const cbRef = useRef(options);
  cbRef.current = options;

  const [status, setStatus] = useState<ConnectionStatus>("disconnected");

  useEffect(() => {
    if (!enabled) {
      setStatus("disconnected");
      return;
    }

    let lastEventId: string | null = null;
    let es: EventSource | null = null;
    let retries = 0;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let unmounted = false;

    function connect() {
      if (unmounted) return;
      setStatus(retries > 0 ? "reconnecting" : "connecting");

      const url = lastEventId
        ? `/api/stream?last_event_id=${encodeURIComponent(lastEventId)}`
        : "/api/stream";
      es = createEventSource(url);

      es.onopen = () => {
        if (unmounted) return;
        retries = 0;
        setStatus("connected");
      };

      const deliver = (eventType: string, e: MessageEvent<string>, named: boolean) => {
        if (unmounted) return;
        if (e.lastEventId) {
          lastEventId = e.lastEventId;
        }
        try {
          const msg = JSON.parse(e.data);
          // A named event's data is the payload itself; an unnamed one carries
          // its type inside the envelope.
          const type: string = named ? eventType : msg.event || msg.type || "message";
          const data: Record<string, unknown> = named ? msg : msg.data || msg;

          const filter = cbRef.current.eventTypes;
          if (filter && filter.length > 0 && !filter.includes(type)) return;

          cbRef.current.onEvent?.(type, data);
        } catch {
          // malformed payload
        }
      };

      es.onmessage = (e) => deliver("message", e, false);
      for (const type of typesKey ? typesKey.split("\n") : []) {
        if (type === "message") continue;
        es.addEventListener(type, (e) => deliver(type, e as MessageEvent<string>, true));
      }

      es.onerror = () => {
        if (unmounted) return;
        es?.close();
        es = null;

        if (retries < 20) {
          const delay = Math.min(BASE_DELAY * 2 ** retries, MAX_RECONNECT_DELAY);
          retries++;
          setStatus("reconnecting");
          timer = setTimeout(connect, delay);
        } else {
          setStatus("disconnected");
        }
      };
    }

    void isEventStreamAvailable().then((available) => {
      if (unmounted) return;
      if (!available) {
        setStatus("disconnected");
        return;
      }
      connect();
    });

    return () => {
      unmounted = true;
      if (timer) clearTimeout(timer);
      if (es) {
        es.onmessage = null;
        es.onerror = null;
        es.close();
      }
    };
  }, [enabled, typesKey]);

  return { status };
}
