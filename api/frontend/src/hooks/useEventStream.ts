"use client";

import { useEffect, useRef, useState } from "react";
import { subscribeStream, type ConnectionStatus } from "@/lib/event-bus";

export type { ConnectionStatus } from "@/lib/event-bus";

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

/**
 * Subscribe to the platform-wide `/api/stream` SSE bus.
 *
 * Every caller in the tab shares one connection (`@/lib/event-bus`); this hook
 * adds its event types to it for as long as the component is mounted.
 */
export function useEventStream(options: UseEventStreamOptions = {}): {
  status: ConnectionStatus;
} {
  const { enabled = true } = options;
  // A changed list resubscribes with the new names.
  const typesKey = (options.eventTypes ?? []).join("\n");
  const onEventRef = useRef(options.onEvent);
  useEffect(() => {
    onEventRef.current = options.onEvent;
  });

  const [status, setStatus] = useState<ConnectionStatus>("disconnected");

  useEffect(() => {
    if (!enabled) return;
    const types = typesKey ? typesKey.split("\n") : [];
    const unsubscribe = subscribeStream(types, (type, data) => onEventRef.current?.(type, data), setStatus);
    return () => {
      unsubscribe();
      setStatus("disconnected");
    };
  }, [enabled, typesKey]);

  return { status: enabled ? status : "disconnected" };
}
