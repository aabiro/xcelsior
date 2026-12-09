/**
 * Copy helpers that need the translator: tier and badge names, units, and the
 * phrases built from API figures. Pure; `t` is passed in.
 */
import type { Badge, BadgeProgress, TierKey, TierRequirement } from "@/lib/profile-api";
import { badgeVisual } from "@/features/profile/badge-catalog";
import { agoKey, bpsToPct, fill, formatCount, formatPct, relativeAgo } from "@/features/profile/format";
import { numberLocale } from "./format";

export type Translate = (key: string, vars?: Record<string, string | number>) => string;

export function tf(t: Translate, key: string, vars: Record<string, string | number>): string {
  return fill(t(key), vars);
}

export function tierName(t: Translate, tier: TierKey): string {
  return t(`profile.tier.${tier}`);
}

/** "99.7%" / "99,7 %". */
export function pctText(t: Translate, value: number, locale: string, digits = 1): string {
  return tf(t, "profile.pct", { n: formatPct(value, locale, digits) });
}

/** A share in basis points: 8700 → "87%" / "87 %". */
export function bpsText(t: Translate, bps: number, locale: string): string {
  return tf(t, "profile.pct", { n: bpsToPct(bps, locale) });
}

/** "30 days", "1 job", "99.5%". */
export function unitText(t: Translate, unit: BadgeProgress["unit"], value: number, locale: string): string {
  if (unit === "percent") return tf(t, "profile.unit.percent", { n: formatPct(value, locale) });
  const n = formatCount(value, locale);
  const singular = Math.round(value) === 1;
  const key = unit === "days" ? (singular ? "day" : "days") : unit === "hours" ? (singular ? "hour" : "hours") : singular ? "job" : "jobs";
  return tf(t, `profile.unit.${key}`, { n });
}

/** "3 h", "2 days": how long ago, or null before the clock is known. */
export function agoText(t: Translate, iso: string | null | undefined, now: number | null): string | null {
  if (now === null) return null;
  const ago = relativeAgo(iso, now);
  return ago ? tf(t, agoKey(ago.unit), { n: ago.n }) : null;
}

export function badgeName(t: Translate, key: string): string {
  const v = badgeVisual(key);
  return v ? t(v.nameKey) : key;
}

export function badgeTitle(t: Translate, key: string): string {
  const v = badgeVisual(key);
  return v ? t(v.titleKey) : key;
}

/** The badge's description, with its threshold from the API. */
export function badgeDesc(t: Translate, badge: Pick<Badge, "key" | "requirement">, locale: string): string {
  const v = badgeVisual(badge.key);
  if (!v) return "";
  const req = badge.requirement ? unitText(t, badge.requirement.unit, badge.requirement.value, locale) : "";
  return tf(t, v.descKey, { req });
}

/** What a badge in progress still needs, or null when the API gave no measure. */
export function badgeLeft(t: Translate, badge: Pick<Badge, "progress">, locale: string): string | null {
  const p = badge.progress;
  if (!p) return null;
  return unitText(t, p.unit, Math.max(0, p.target - p.current), locale);
}

/** One requirement of a tier, as a phrase: "30 days hosted", "99% success". */
export function requirementText(t: Translate, r: Pick<TierRequirement, "key" | "target">, locale: string): string {
  switch (r.key) {
    case "days_hosted":
      return tf(t, "profile.req.days_hosted", { n: formatCount(r.target, locale) });
    case "counted_jobs":
      return tf(t, "profile.req.counted_jobs", { n: formatCount(r.target, locale) });
    case "success_pct":
      return tf(t, "profile.req.success_pct", { pct: pctText(t, r.target, locale) });
    case "uptime_pct":
      return tf(t, "profile.req.uptime_pct", { pct: pctText(t, r.target, locale) });
    case "no_drops_days":
      return tf(t, "profile.req.no_drops_days", { n: formatCount(r.target, locale) });
  }
}

/** Every requirement of a tier as one sentence, or null when it has none. */
export function requirementsSentence(t: Translate, reqs: TierRequirement[], locale: string): string | null {
  if (!reqs.length) return null;
  const list = reqs.map((r) => requirementText(t, r, locale)).join(", ");
  const sentence = tf(t, "profile.journey.requirements", { list });
  return sentence.charAt(0).toLocaleUpperCase(numberLocale(locale)) + sentence.slice(1);
}

/**
 * How far a tier still is: the days left when only time stands between, or how
 * many requirements are met.
 */
export function tierDistance(t: Translate, reqs: TierRequirement[], locale: string): string | null {
  if (!reqs.length) return null;
  const unmet = reqs.filter((r) => !r.met);
  if (!unmet.length) return null;
  const timeOnly = unmet.every((r) => r.key === "days_hosted" || r.key === "no_drops_days");
  if (timeOnly) {
    const days = Math.max(...unmet.map((r) => Math.max(0, r.target - r.current)));
    return unitText(t, "days", days, locale);
  }
  return tf(t, "profile.journey.reqs_met", { met: reqs.length - unmet.length, total: reqs.length });
}
