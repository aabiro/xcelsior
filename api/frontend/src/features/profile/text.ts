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

/** The weekday names of `days` (Monday = 0, as hosts/ladder.py counts them). */
function weekdayNames(days: number[], locale: string, width: "long" | "short"): string[] {
  const format = new Intl.DateTimeFormat(numberLocale(locale), { weekday: width, timeZone: "UTC" });
  // 2026-12-14 was a Monday.
  return days.map((d) => format.format(new Date(Date.UTC(2026, 11, 14 + d))));
}

/** "Paid every Monday and Thursday", "Paid every day": a tier's payout days. */
export function payoutText(t: Translate, days: number[], locale: string): string {
  if (days.length >= 7) return t("profile.payout.every_day");
  const list = new Intl.ListFormat(numberLocale(locale), { style: "long", type: "conjunction" });
  return tf(t, "profile.payout.every", { days: list.format(weekdayNames(days, locale, "long")) });
}

/** "Mon, Thu", "Daily": a tier's payout days in a word or two. */
export function payoutDays(t: Translate, days: number[], locale: string): string {
  if (days.length >= 7) return t("profile.payout.daily");
  const list = new Intl.ListFormat(numberLocale(locale), { style: "short", type: "unit" });
  return list.format(weekdayNames(days, locale, "short"));
}

/** "Paid Mon, Thu", "Paid daily": a tier's payout days, short enough for the road. */
export function payoutShort(t: Translate, days: number[], locale: string): string {
  if (days.length >= 7) return t("profile.payout.daily_short");
  return tf(t, "profile.payout.on_short", { days: payoutDays(t, days, locale) });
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

/**
 * A tier not reached yet, as a tag: "5 days away" when only time stands
 * between, else "1 of 4 met".
 */
export function tierAway(t: Translate, reqs: TierRequirement[], locale: string): string | null {
  const unmet = reqs.filter((r) => !r.met);
  if (!unmet.length) return null;
  const timeOnly = unmet.every((r) => r.key === "days_hosted" || r.key === "no_drops_days");
  const distance = tierDistance(t, reqs, locale);
  if (!distance) return null;
  return timeOnly ? tf(t, "profile.journey.away", { left: distance }) : distance;
}

/** Requirements measured in days or jobs: they have a distance left and a bar. */
export function requirementIsCount(r: Pick<TierRequirement, "key">): boolean {
  return r.key === "days_hosted" || r.key === "counted_jobs" || r.key === "no_drops_days";
}

/** Where the account stands on one requirement: "25 days", "0 jobs", "98.3%". */
export function requirementNow(t: Translate, r: Pick<TierRequirement, "key" | "current">, locale: string): string {
  if (r.key === "counted_jobs") return unitText(t, "jobs", r.current, locale);
  if (r.key === "days_hosted" || r.key === "no_drops_days") return unitText(t, "days", r.current, locale);
  // Two decimals, so 99.86% short of 99.9% never reads as 99.9%.
  return pctText(t, r.current, locale, 2);
}

/** What is still missing on a count requirement: "5 days to go", or null when met. */
export function requirementLeft(t: Translate, r: TierRequirement, locale: string): string | null {
  if (r.met || !requirementIsCount(r)) return null;
  const unit = r.key === "counted_jobs" ? "jobs" : "days";
  return tf(t, "profile.journey.to_go", { left: unitText(t, unit, Math.max(0, r.target - r.current), locale) });
}

/**
 * What counts toward one requirement, in the owner's voice ("how to get it")
 * or a visitor's. The rules' figures come with the requirement from
 * hosts/ladder.py; a line whose figure is missing is left out.
 */
export function requirementHow(t: Translate, r: TierRequirement, locale: string, owner: boolean): string | null {
  const voice = owner ? "how" : "what";
  switch (r.key) {
    case "counted_jobs":
      if (r.min_minutes == null || r.max_renter_pct == null) return null;
      return tf(t, `profile.journey.${voice}.counted_jobs`, {
        minutes: formatCount(r.min_minutes, locale),
        pct: pctText(t, r.max_renter_pct, locale, 0),
      });
    case "success_pct":
    case "uptime_pct":
      if (r.window_days == null) return null;
      return tf(t, `profile.journey.${voice}.${r.key}`, { days: formatCount(r.window_days, locale) });
    default:
      return t(`profile.journey.${voice}.${r.key}`);
  }
}
