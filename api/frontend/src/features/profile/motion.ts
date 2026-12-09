"use client";

/**
 * The profile's motion: whether it may move at all, when a section is on
 * screen, numbers that count up, and a clock for relative times. Every hook
 * stands still under `prefers-reduced-motion` and renders the final state on
 * the server, so a visitor without JavaScript sees real figures.
 */
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";

const QUERY = "(prefers-reduced-motion: reduce)";

function subscribeMotion(onChange: () => void) {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return () => {};
  const mq = window.matchMedia(QUERY);
  mq.addEventListener?.("change", onChange);
  return () => mq.removeEventListener?.("change", onChange);
}

function reducedNow(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false;
  return window.matchMedia(QUERY).matches;
}

/** True when the visitor asked for less motion. The server assumes motion is fine. */
export function useReducedMotion(): boolean {
  return useSyncExternalStore(subscribeMotion, reducedNow, () => false);
}

const noopSubscribe = () => () => {};

/** False on the server and during hydration, true after: motion is armed only where JavaScript can also disarm it. */
export function useMounted(): boolean {
  return useSyncExternalStore(
    noopSubscribe,
    () => true,
    () => false,
  );
}

// One shared one-second clock for every relative time on the page.
const clockListeners = new Set<() => void>();
let clockNow = 0;
let clockTimer: ReturnType<typeof setInterval> | null = null;

function subscribeClock(onTick: () => void) {
  clockListeners.add(onTick);
  if (!clockTimer) {
    clockNow = Date.now();
    clockTimer = setInterval(() => {
      clockNow = Date.now();
      clockListeners.forEach((listener) => listener());
    }, 1000);
  }
  return () => {
    clockListeners.delete(onTick);
    if (!clockListeners.size && clockTimer) {
      clearInterval(clockTimer);
      clockTimer = null;
    }
  };
}

function readClock(): number {
  if (!clockNow) clockNow = Date.now();
  return clockNow;
}

/** Milliseconds since the epoch, ticking each second; null on the server so both renders agree. */
export function useNow(): number | null {
  return useSyncExternalStore<number | null>(subscribeClock, readClock, () => null);
}

/**
 * Whether an element has been on screen. Once seen it stays seen. Without an
 * IntersectionObserver, or when it never reports, the element counts as seen
 * after `fallbackMs`, so nothing can stay hidden.
 */
export function useInView<T extends Element>(threshold = 0.2, fallbackMs = 3000): [(node: T | null) => void, boolean] {
  const [seen, setSeen] = useState(false);
  const observer = useRef<IntersectionObserver | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const ref = useCallback(
    (node: T | null) => {
      observer.current?.disconnect();
      if (timer.current) clearTimeout(timer.current);
      if (!node || seen) return;
      if (typeof IntersectionObserver === "undefined") {
        timer.current = setTimeout(() => setSeen(true), 0);
        return;
      }
      let heard = false;
      observer.current = new IntersectionObserver(
        (entries) => {
          heard = true;
          if (entries.some((e) => e.isIntersecting)) {
            setSeen(true);
            observer.current?.disconnect();
          }
        },
        { threshold },
      );
      observer.current.observe(node);
      timer.current = setTimeout(() => {
        if (!heard) setSeen(true);
      }, fallbackMs);
    },
    [seen, threshold, fallbackMs],
  );

  useEffect(
    () => () => {
      observer.current?.disconnect();
      if (timer.current) clearTimeout(timer.current);
    },
    [],
  );

  return [ref, seen];
}

/**
 * 0 to 1 over `duration` ms on the design's ease-out cubic, once `start` turns
 * true. It reads 1 on the server, under reduced motion, and until it starts, so
 * the real figure is what renders when nothing animates.
 */
export function useProgress(start: boolean, duration = 1800): number {
  const reduced = useReducedMotion();
  const [t, setT] = useState(1);

  useEffect(() => {
    if (!start || reduced) return;
    let raf = 0;
    let t0 = 0;
    const step = (now: number) => {
      if (!t0) t0 = now;
      const x = Math.min(1, (now - t0) / duration);
      setT(1 - Math.pow(1 - x, 3));
      if (x < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [start, reduced, duration]);

  return reduced ? 1 : t;
}
