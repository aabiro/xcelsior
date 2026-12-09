import { useEffect, useState } from "react";
import { relativeAgo } from "@/features/profile/format";
import type { Presence } from "@/lib/profile-api";
import { numberLocale } from "@/features/profile/format";

type T = (key: string, vars?: Record<string, string | number>) => string;

/** The clock, read again every `everyMs`, so "5 min ago" keeps moving while a page is open. */
export function useNow(everyMs = 30_000): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), everyMs);
    return () => clearInterval(id);
  }, [everyMs]);
  return now;
}

/** "5 min", "3 h", "2 days": how long ago, in the profile page's units. */
export function agoText(t: T, iso: string | null | undefined, now: number): string | null {
  const ago = relativeAgo(iso, now);
  return ago ? t(`dash.messages.ago_${ago.unit}`, { n: ago.n }) : null;
}

/** "Online", "Last seen 5 min ago", or null when the person hides it or was never seen. */
export function presenceText(t: T, presence: Presence, now: number): string | null {
  if (presence.state === "online") return t("dash.messages.online");
  if (presence.state !== "offline") return null;
  const ago = agoText(t, presence.last_seen_at, now);
  return ago ? t("dash.messages.last_seen", { ago }) : null;
}

/** A message's time: the clock today, the date and clock before that. */
export function stampText(iso: string, locale: string, now: number): string {
  const at = new Date(iso);
  if (Number.isNaN(at.getTime())) return "";
  const tag = numberLocale(locale);
  const sameDay = new Date(now).toDateString() === at.toDateString();
  return sameDay
    ? at.toLocaleTimeString(tag, { hour: "numeric", minute: "2-digit" })
    : at.toLocaleString(tag, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}
