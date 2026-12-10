"use client";

/**
 * Small pieces the record, protection, reviews and partner sections share:
 * colour helpers from the design, the reduced-motion switch, the "first time
 * on screen" observer, the count-up clock and locale-aware formatting.
 */
import { useEffect, useState, useSyncExternalStore, type RefObject } from "react";
import { countryLabel, formatMonth, numberLocale } from "../format";
import { useProgress, useReducedMotion as useSharedReducedMotion } from "../motion";

export const rgba = (hex: string, a: number) => {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
};
export const lg = (a: string, b: string, c?: string) =>
  `linear-gradient(100deg, ${a}, ${b}${c ? `, ${c}` : ""})`;
export const grad = (a: string, b: string) => `linear-gradient(140deg, ${a}, ${b})`;

/** The avatar gradients the design gives renters and team members. */
export const AVATAR_COLOURS: [string, string][] = [
  ["#7ff0ff", "#9b6dff"],
  ["#6ee7b7", "#0e9f96"],
  ["#fde68a", "#ff9f43"],
  ["#ffb4a0", "#ff6f91"],
  ["#c9b2ff", "#7c3aed"],
  ["#7ff0ff", "#1e7bff"],
];

/** A stable gradient for a person, so the same renter keeps the same colour everywhere. */
export function avatarGradient(seed: string): string {
  const [a, b] = AVATAR_COLOURS[colourIndex(seed)];
  return grad(a, b);
}

function colourIndex(seed: string): number {
  let h = 0;
  for (let i = 0; i < seed.length; i++) h = (h * 31 + seed.charCodeAt(i)) >>> 0;
  return h % AVATAR_COLOURS.length;
}

/**
 * Gradients for a row of overlapping avatars: each person's own, except that
 * two neighbours never share one (the next colour is taken instead), so the
 * circles stay apart.
 */
export function neighbourGradients(seeds: string[]): string[] {
  const n = AVATAR_COLOURS.length;
  let prev = -1;
  return seeds.map((seed) => {
    let k = colourIndex(seed);
    if (k === prev) k = (k + 1) % n;
    prev = k;
    const [a, b] = AVATAR_COLOURS[k];
    return grad(a, b);
  });
}

/** Two letters for an avatar without a picture: "Mira Lab" -> "ML", "tjk" -> "TJ". */
export function initialsOf(name: string): string {
  const words = name
    .replace(/^@/, "")
    .split(/[\s._-]+/)
    .filter(Boolean);
  if (words.length >= 2) return (words[0][0] + words[1][0]).toUpperCase();
  return (words[0] ?? "?").slice(0, 2).toUpperCase();
}

/** True when the visitor asked the system for less motion (the profile's one switch, from motion.ts). */
export const useReducedMotion = useSharedReducedMotion;

const noSubscribe = () => () => {};
const canObserve = () => typeof window !== "undefined" && "IntersectionObserver" in window;

/**
 * The first time an element is on screen. Content is only hidden ("armed")
 * once the observer is known to exist, and is shown anyway if the observer
 * never reports within three seconds (an off-screen render, a print, an
 * export), exactly as the design's shield does.
 */
export function useSeen(ref: RefObject<Element | null>): { armed: boolean; seen: boolean } {
  const armed = useSyncExternalStore(noSubscribe, canObserve, () => false);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el || !armed || seen) return;
    let heard = false;
    const io = new IntersectionObserver(
      (entries) => {
        heard = true;
        if (entries.some((x) => x.isIntersecting)) {
          setSeen(true);
          io.disconnect();
        }
      },
      { threshold: 0.2 },
    );
    io.observe(el);
    const timer = window.setTimeout(() => {
      if (!heard) setSeen(true);
    }, 3000);
    return () => {
      io.disconnect();
      window.clearTimeout(timer);
    };
  }, [ref, armed, seen]);
  return { armed, seen };
}

/** The design's count-up (0 to 1, cubic ease-out), shared with the rest of the profile. */
export const useCountUp = useProgress;

export type UiLocale = "en" | "fr";
export const intlLocale = (l: UiLocale) => numberLocale(l);

export function fmtNumber(v: number, locale: UiLocale, digits = 0): string {
  return v.toLocaleString(intlLocale(locale), {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

/** "Dec 7" / "7 déc." in UTC, the day the platform recorded it. */
export function fmtMonthDay(iso: string | null | undefined, locale: UiLocale): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString(intlLocale(locale), { month: "short", day: "numeric", timeZone: "UTC" });
}

/** "Apr 2026" in UTC. */
export function fmtMonthYear(iso: string | null | undefined, locale: UiLocale): string {
  return formatMonth(iso, locale);
}

/** "Apr" for a YYYY-MM or YYYY-MM-DD string, in UTC. */
export function fmtMonthShort(day: string, locale: UiLocale): string {
  const d = new Date(day.length === 7 ? `${day}-01T00:00:00Z` : `${day}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString(intlLocale(locale), { month: "short", timeZone: "UTC" }).replace(".", "");
}

/** A job's length as the design writes it: hours when an hour or more, minutes below. */
export function jobLength(seconds: number): { unit: "h" | "min"; n: number } {
  if (seconds >= 3600) return { unit: "h", n: Math.round(seconds / 3600) };
  return { unit: "min", n: Math.max(1, Math.round(seconds / 60)) };
}

/** A country named in the visitor's language, from its ISO 3166 code. */
export function countryName(code: string, locale: UiLocale): string {
  return countryLabel(code, locale);
}
