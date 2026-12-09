"use client";

/**
 * The partner's GPUs from `/api/profiles/{handle}/pod`, read again every
 * 15 seconds while the tab is visible (no live stream), and on demand after
 * the owner drains a machine or a renter asks to be told.
 */
import { useCallback, useEffect, useState } from "react";
import { profileApi, type Pod } from "@/lib/profile-api";

export function usePod(handle: string, everyMs = 15_000): { pod: Pod | null; failed: boolean; reload: () => void } {
  const [tick, setTick] = useState(0);
  const [state, setState] = useState<{ handle: string; pod: Pod | null; failed: boolean }>({
    handle,
    pod: null,
    failed: false,
  });

  useEffect(() => {
    let live = true;
    const load = () =>
      profileApi.pod(handle).then(
        (pod) => live && setState({ handle, pod, failed: false }),
        () => live && setState((s) => (s.handle === handle && s.pod ? s : { handle, pod: null, failed: true })),
      );
    load();
    const id = window.setInterval(() => {
      if (document.visibilityState === "visible") load();
    }, everyMs);
    return () => {
      live = false;
      window.clearInterval(id);
    };
  }, [handle, everyMs, tick]);

  const reload = useCallback(() => setTick((n) => n + 1), []);
  if (state.handle !== handle) return { pod: null, failed: false, reload };
  return { pod: state.pod, failed: state.failed, reload };
}
