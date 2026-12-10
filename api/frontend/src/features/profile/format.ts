/**
 * Formatting for the public profile: relative times, figures, links and the
 * share snippet. Pure functions, shared by the page, the server render and the
 * share card, so every surface says the same thing the same way.
 */
import type { ProfileLinks, PublicProfile } from "@/lib/profile-api";

export const SITE_ORIGIN = "https://xcelsior.ca";

/** `{name}` placeholders filled from `vars`; unknown names stay as written. */
export function fill(template: string, vars: Record<string, string | number> = {}): string {
  return template.replace(/\{(\w+)\}/g, (whole, name: string) =>
    Object.prototype.hasOwnProperty.call(vars, name) ? String(vars[name]) : whole,
  );
}

// ── relative time ─────────────────────────────────────────────────────────

export type AgoUnit = "s" | "min" | "h" | "day" | "days";

/**
 * How long ago `iso` was, in the one unit the page shows: seconds under a
 * minute, minutes under an hour, hours under a day, then days. Always whole
 * and at least 1 of its unit, so "last seen 0 s ago" never appears. Null for a
 * missing or unreadable time.
 */
export function relativeAgo(iso: string | null | undefined, now: number): { n: number; unit: AgoUnit } | null {
  if (!iso) return null;
  const at = Date.parse(iso);
  if (!Number.isFinite(at)) return null;
  const seconds = Math.max(0, Math.floor((now - at) / 1000));
  if (seconds < 60) return { n: Math.max(1, seconds), unit: "s" };
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return { n: minutes, unit: "min" };
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return { n: hours, unit: "h" };
  const days = Math.floor(hours / 24);
  return { n: days, unit: days === 1 ? "day" : "days" };
}

/** The i18n key that renders a relative time's number and unit. */
export function agoKey(unit: AgoUnit): string {
  return `profile.time.${unit}`;
}

/** Offline for under a day reads amber (recent); longer reads muted. */
export function isRecentlySeen(iso: string | null | undefined, now: number): boolean {
  const ago = relativeAgo(iso, now);
  return !!ago && (ago.unit === "s" || ago.unit === "min" || ago.unit === "h");
}

// ── figures ───────────────────────────────────────────────────────────────

export function formatCount(value: number, locale: string): string {
  return Math.round(value).toLocaleString(numberLocale(locale));
}

/** A percentage's number, one decimal unless whole: 99.7, 100, 98. */
export function formatPct(value: number, locale: string, digits = 1): string {
  const rounded = Number(value.toFixed(digits));
  const whole = Number.isInteger(rounded);
  return rounded.toLocaleString(numberLocale(locale), {
    minimumFractionDigits: whole ? 0 : digits,
    maximumFractionDigits: digits,
  });
}

/** Basis points as a whole percentage: 8500 → "85". */
export function bpsToPct(bps: number, locale: string): string {
  return formatPct(bps / 100, locale, 1);
}

/**
 * The number and date locale for the page's language. Only the language: no
 * country is implied, because Xcelsior is global.
 */
export function numberLocale(locale: string): string {
  return locale === "fr" ? "fr" : "en";
}

/**
 * An amount from integer micros, the way the rest of the app shows money:
 * "$0.49" ("0,49 $" in French), whole dollars with `digits` 0. Micros carry no
 * currency, so none is named or assumed here; currency appears only on payment,
 * invoice and tax surfaces.
 */
export function formatMicrosAmount(micros: number, locale: string, digits: 0 | 2 = 2): string {
  const abs = Math.abs(micros);
  const value = digits === 0 ? Math.round(abs / 1_000_000) : Math.round(abs / 10_000) / 100;
  const sign = micros < 0 && value !== 0 ? "-" : "";
  const n = value.toLocaleString(numberLocale(locale), {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  return locale === "fr" ? `${sign}${n}\u00a0$` : `${sign}$${n}`;
}

/** Whole dollars from integer micros: 1_819_000_000 → "$1,819" ("1 819 $" in French). */
export function formatWholeMoney(micros: number, locale: string): string {
  return formatMicrosAmount(micros, locale, 0);
}

/** "Apr 14, 2026" / "14 avr. 2026". */
export function formatDay(iso: string | null | undefined, locale: string): string {
  if (!iso) return "";
  const at = new Date(iso);
  if (!Number.isFinite(at.getTime())) return "";
  return at.toLocaleDateString(numberLocale(locale), {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });
}

/** "Apr 2026" / "avr. 2026". */
export function formatMonth(iso: string | null | undefined, locale: string): string {
  if (!iso) return "";
  const at = new Date(iso);
  if (!Number.isFinite(at.getTime())) return "";
  return at.toLocaleDateString(numberLocale(locale), {
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
}

/** A country code by name, in the page's language: "DE" → "Germany". */
export function countryLabel(code: string, locale: string): string {
  if (!code) return "";
  try {
    return new Intl.DisplayNames([numberLocale(locale), "en"], { type: "region" }).of(code.toUpperCase()) ?? "";
  } catch {
    return "";
  }
}

// ── links the owner adds ──────────────────────────────────────────────────

export type LinkKey = keyof ProfileLinks;

/** The longest value each link takes; the website's is `WEBSITE_MAX` in core/profiles.py. */
export const LINK_LIMITS = { github: 39, huggingface: 96, website: 200 } as const;

/** The card's text limits, `TAGLINE_MAX` and `ABOUT_MAX` in core/profiles.py. */
export const TAGLINE_MAX = 120;
export const ABOUT_MAX = 1200;

const LINK_PATTERNS: Record<LinkKey, RegExp> = {
  // GitHub: letters, digits, single hyphens, no leading or trailing hyphen.
  github: /^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$/,
  huggingface: /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/,
  // A host name (international ones too), an optional port and path; no
  // scheme, no spaces.
  website:
    /^(?:[\p{L}\p{N}](?:[\p{L}\p{N}-]{0,61}[\p{L}\p{N}])?\.)+(?:\p{L}{2,63}|xn--[a-z0-9-]{1,59})(?::\d{1,5})?(?:[/?#]\S*)?$/iu,
};

/** What the owner typed, cleaned: the site and scheme stripped, the @ dropped. */
export function normaliseLink(key: LinkKey, raw: string): string {
  let value = raw.trim();
  if (key === "website") {
    value = value.replace(/^https?:\/\//i, "").replace(/\/+$/, "");
    return value;
  }
  value = value.replace(/^@/, "");
  const prefixes =
    key === "github"
      ? [/^(?:https?:\/\/)?(?:www\.)?github\.com\//i]
      : [/^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\//i];
  for (const prefix of prefixes) value = value.replace(prefix, "");
  return value.replace(/\/+$/, "");
}

/** Empty is fine (no link); anything else must look like what it claims to be. */
export function linkProblem(key: LinkKey, value: string): "invalid" | null {
  if (!value) return null;
  return LINK_PATTERNS[key].test(value) ? null : "invalid";
}

export function linkHref(key: LinkKey, value: string): string {
  if (key === "github") return `https://github.com/${value}`;
  if (key === "huggingface") return `https://huggingface.co/${value}`;
  return `https://${value}`;
}

export function linkText(key: LinkKey, value: string): string {
  if (key === "github") return `github.com/${value}`;
  if (key === "huggingface") return `hf.co/${value}`;
  return value;
}

/**
 * The owner's links in the design's order, empty ones left out. The API keeps
 * a website as it was entered, scheme and all, so each is cleaned first.
 */
export function profileLinks(links: ProfileLinks): { key: LinkKey; href: string; text: string }[] {
  return (["github", "huggingface", "website"] as const)
    .map((key) => ({ key, value: normaliseLink(key, links[key] || "") }))
    .filter(({ key, value }) => value && !linkProblem(key, value))
    .map(({ key, value }) => ({ key, href: linkHref(key, value), text: linkText(key, value) }));
}

// ── showcase ──────────────────────────────────────────────────────────────

export const SHOWCASE_MAX = 3;

/**
 * Toggle a badge on the card: off if it is there; otherwise added, and when the
 * card already holds three the oldest pick makes room (the design's rule).
 */
export function toggleShowcase(current: string[], key: string): string[] {
  if (current.includes(key)) return current.filter((k) => k !== key);
  const next = [...current, key];
  return next.length > SHOWCASE_MAX ? next.slice(next.length - SHOWCASE_MAX) : next;
}

// ── share ─────────────────────────────────────────────────────────────────

export function profilePath(handle: string): string {
  return `/@${handle}`;
}

export function profileUrl(handle: string): string {
  return `${SITE_ORIGIN}${profilePath(handle)}`;
}

/**
 * Where the page shows the README badge from: the API's live badge at
 * `/@handle/badge.svg`, or the badge a sample profile carries inline (the
 * admin's sample page, where no account stands behind the handle).
 */
export function badgeImageSrc(profile: Pick<PublicProfile, "handle" | "share">): string {
  return profile.share.badge_inline || `${profilePath(profile.handle)}/badge.svg`;
}

/** The README snippet: the live badge, linking to the profile. */
export function badgeMarkdown(profile: Pick<PublicProfile, "handle" | "share">): string {
  const url = profile.share.url || profileUrl(profile.handle);
  const badge = profile.share.badge_svg_url || `${profileUrl(profile.handle)}/badge.svg`;
  return `[![Xcelsior host @${profile.handle}](${badge})](${url})`;
}

// ── tiers ─────────────────────────────────────────────────────────────────

export const TIER_ORDER = ["operator", "veteran", "elite", "zenith"] as const;

export function tierRank(tier: string | null | undefined): number {
  return tier ? TIER_ORDER.indexOf(tier as (typeof TIER_ORDER)[number]) : -1;
}
