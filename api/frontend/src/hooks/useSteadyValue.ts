"use client";

import { useEffect, useRef, useState } from "react";

/**
 * How often a running cost or balance changes on screen. Status and logs still
 * update as fast as they arrive; money moves once a minute, so a dashboard
 * reads like a statement, not a ticker counting down.
 */
export const MONEY_REFRESH_MS = 60_000;

/**
 * Hold a fast-changing figure steady: while `live`, the shown value changes at
 * most once per `everyMs`, and then to the latest value. When the figure stops
 * being live (a run stopped or finished), the true value shows at once.
 */
export function useSteadyValue<T>(
  value: T,
  { live = true, everyMs = MONEY_REFRESH_MS }: { live?: boolean; everyMs?: number } = {},
): T {
  const [shown, setShown] = useState(value);
  const shownAt = useRef(0);
  const latest = useRef(value);

  useEffect(() => {
    latest.current = value;
    if (Object.is(value, shown)) return;
    // The first real figure (after loading) shows at once; so does every
    // figure once it is no longer live.
    const first = shown === null || shown === undefined;
    const wait = live && !first ? Math.max(0, shownAt.current + everyMs - Date.now()) : 0;
    const timer = setTimeout(() => {
      shownAt.current = Date.now();
      setShown(latest.current);
    }, wait);
    return () => clearTimeout(timer);
  }, [value, shown, live, everyMs]);

  useEffect(() => {
    if (shownAt.current === 0) shownAt.current = Date.now();
  }, []);

  return live ? shown : value;
}
