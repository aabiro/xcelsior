/**
 * Server-side reads of public profiles (`GET /api/profiles/{handle}`) and what
 * the page's head is built from: title, description, robots, JSON-LD.
 *
 * A signed-in visitor's page read forwards their cookie, so the owner sees
 * their own private profile and every viewer gets their own `viewer` block;
 * that read is never cached. A signed-out read is shared for 30 seconds. Reads made for everyone (the share card, the sitemap) carry no
 * cookie and are cached briefly. A failed read is reported as such, never as
 * "no profile".
 */
import { cache } from "react";
import { headers } from "next/headers";
import type { Metadata } from "next";
import type { ProfileKind, PublicProfile } from "@/lib/profile-api";
import {
  SITE_ORIGIN,
  fill,
  formatCount,
  formatPct,
  profilePath,
  profileUrl,
  profileLinks,
} from "@/features/profile/format";

const BACKEND = (process.env.INTERNAL_API_URL || process.env.NEXT_PUBLIC_API_URL || "https://xcelsior.ca").replace(/\/$/, "");

/** Public reads (share card, sitemap) are reused for this long. */
export const PUBLIC_PROFILE_REVALIDATE_SECONDS = 300;

export type ProfileRead = { kind: "ok"; profile: PublicProfile } | { kind: "missing" } | { kind: "error" };

type Translate = (key: string) => string;

const HANDLE_SHAPE = /^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$/i;

/**
 * The handle as the API should see it, or null when it cannot be one. The API
 * folds case and follows held renames; this only refuses what no handle could
 * be (dots, slashes, spaces), so those never reach it.
 */
export function plausibleHandle(raw: string): string | null {
  let value = raw;
  try {
    value = decodeURIComponent(raw);
  } catch {
    return null;
  }
  value = value.trim().replace(/^@/, "");
  return HANDLE_SHAPE.test(value) ? value : null;
}

/**
 * Where the visitor belongs when the API answered for a different spelling: a
 * renamed handle, or the same one in other case. Null when the URL is already
 * the profile's own.
 */
export function profileRedirectTarget(requested: string, profile: Pick<PublicProfile, "handle">): string | null {
  if (!profile.handle) return null;
  let asked = requested;
  try {
    asked = decodeURIComponent(requested);
  } catch {
    /* compared as given */
  }
  return asked.replace(/^@/, "") === profile.handle ? null : profilePath(profile.handle);
}

export async function fetchProfile(
  handle: string,
  opts: { cookie?: string | null; revalidate?: number } = {},
): Promise<ProfileRead> {
  const clean = plausibleHandle(handle);
  if (!clean) return { kind: "missing" };
  const perViewer = Boolean(opts.cookie);
  try {
    const res = await fetch(`${BACKEND}/api/profiles/${encodeURIComponent(clean)}`, {
      headers: {
        accept: "application/json",
        ...(perViewer ? { cookie: String(opts.cookie) } : {}),
      },
      // A read made with someone's cookie answers for that person only.
      ...(perViewer || !opts.revalidate ? { cache: "no-store" as const } : { next: { revalidate: opts.revalidate } }),
      signal: AbortSignal.timeout(5000),
    });
    if (res.status === 404) return { kind: "missing" };
    if (!res.ok) return { kind: "error" };
    const body = (await res.json()) as PublicProfile;
    if (!body || typeof body.handle !== "string") return { kind: "error" };
    return { kind: "ok", profile: body };
  } catch {
    return { kind: "error" };
  }
}

/**
 * A signed-out visitor's read is the same for everyone, and the page server
 * reaches the API from one address, so every such read would share one
 * rate-limit bucket. Signed-out reads are therefore shared for this long; the
 * presence line on them is at most this stale.
 */
export const ANONYMOUS_PROFILE_REVALIDATE_SECONDS = 30;

/** Whether a Cookie header carries the session the API reads a viewer from. */
export function hasSessionCookie(cookie: string | null | undefined): boolean {
  return /(?:^|;\s*)xcelsior_session=[^;\s]/.test(cookie ?? "");
}

/**
 * Whether the request may come from someone signed in: either session cookie
 * (the 15-minute access cookie or the 30-day refresh cookie), as proxy.ts
 * counts a session. Picks the profile's chrome before the page is drawn.
 */
export function holdsSessionCookie(cookie: string | null | undefined): boolean {
  return /(?:^|;\s*)xcelsior_(?:session|refresh)=[^;\s]/.test(cookie ?? "");
}

/**
 * Whether the request holds the refresh cookie but not the access cookie: the
 * person is signed in, but this request reads as a stranger until the browser
 * renews the session. The page then reads again from the browser.
 */
export function sessionNeedsRefresh(cookie: string | null | undefined): boolean {
  return holdsSessionCookie(cookie) && !hasSessionCookie(cookie);
}

/** The page's read, as the visitor: once per request, shared by the page and its metadata. */
export const readProfileForRequest = cache(async (handle: string): Promise<ProfileRead> => {
  const jar = await headers();
  const cookie = jar.get("cookie");
  if (hasSessionCookie(cookie)) return fetchProfile(handle, { cookie });
  return fetchProfile(handle, { revalidate: ANONYMOUS_PROFILE_REVALIDATE_SECONDS });
});

/** The months hosted, for the card's signature; empty when the read fails. */
export async function fetchPublicRecordMonths(handle: string): Promise<{ month: string; hours: number }[]> {
  const clean = plausibleHandle(handle);
  if (!clean) return [];
  try {
    const res = await fetch(`${BACKEND}/api/profiles/${encodeURIComponent(clean)}/record`, {
      headers: { accept: "application/json" },
      next: { revalidate: PUBLIC_PROFILE_REVALIDATE_SECONDS },
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) return [];
    const body = await res.json();
    return Array.isArray(body?.months) ? body.months : [];
  } catch {
    return [];
  }
}

export interface PublicIndexItem {
  handle: string;
  kind: ProfileKind;
  updated_at: string;
}

/** Every public profile for the sitemap; null when the read failed (the sitemap then lists none). */
export async function fetchPublicProfileIndex(): Promise<PublicIndexItem[] | null> {
  try {
    const res = await fetch(`${BACKEND}/api/profiles/public-index`, {
      headers: { accept: "application/json" },
      next: { revalidate: PUBLIC_PROFILE_REVALIDATE_SECONDS * 4 },
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) return null;
    const body = await res.json();
    if (!Array.isArray(body?.items)) return null;
    return body.items.filter(
      (item: Partial<PublicIndexItem>): item is PublicIndexItem =>
        typeof item?.handle === "string" && plausibleHandle(item.handle) !== null,
    );
  } catch {
    return null;
  }
}

// ── the head ──────────────────────────────────────────────────────────────

/** Search engines and link previews only see a profile its owner published. */
export function isIndexable(profile: Pick<PublicProfile, "is_public">): boolean {
  return profile.is_public === true;
}

export function profileTitle(profile: Pick<PublicProfile, "display_name" | "handle">, t: Translate): string {
  return fill(t("profile.meta.title"), { name: profile.display_name || profile.handle, handle: profile.handle });
}

/** The tagline, then what the record shows: tier, uptime, hours, jobs. Nothing the API did not report. */
export function profileDescription(profile: PublicProfile, t: Translate, locale: string): string {
  const parts: string[] = [];
  const tagline = profile.tagline.trim();
  if (tagline) parts.push(tagline.replace(/[.\s]+$/, ""));
  if (profile.host && profile.tier) {
    parts.push(fill(t("profile.meta.host"), { tier: t(`profile.tier.${profile.tier}`) }));
  } else {
    parts.push(t("profile.meta.member"));
  }
  const s = profile.stats;
  if (s) {
    if (s.uptime_30d_pct !== null) parts.push(fill(t("profile.meta.uptime"), { pct: formatPct(s.uptime_30d_pct, locale) }));
    if (s.hours_served > 0) parts.push(fill(t("profile.meta.hours"), { n: formatCount(s.hours_served, locale) }));
    if (s.jobs_run > 0) parts.push(fill(t("profile.meta.jobs"), { n: formatCount(s.jobs_run, locale) }));
  }
  const text = parts.join(" · ");
  return text.length > 200 ? `${text.slice(0, 197).trimEnd()}…` : text;
}

export function profileMetadata(profile: PublicProfile, t: Translate, locale: string): Metadata {
  const title = profileTitle(profile, t);
  const description = profileDescription(profile, t, locale);
  const canonical = profileUrl(profile.handle);
  const indexable = isIndexable(profile);
  return {
    title,
    description,
    alternates: { canonical },
    robots: indexable ? { index: true, follow: true } : { index: false, follow: false },
    openGraph: {
      type: "profile",
      title,
      description,
      url: canonical,
      siteName: "Xcelsior",
      username: profile.handle,
    },
    twitter: { card: "summary_large_image", title, description },
  };
}

function absolute(url: string | null): string | undefined {
  if (!url) return undefined;
  if (/^https?:\/\//i.test(url)) return url;
  return url.startsWith("/") ? `${SITE_ORIGIN}${url}` : undefined;
}

/** schema.org ProfilePage: a Person, or an Organization for a partner. */
export function profileJsonLd(profile: PublicProfile): Record<string, unknown> {
  const url = profileUrl(profile.handle);
  const sameAs = profileLinks(profile.links).map((link) => link.href);
  const entity: Record<string, unknown> = {
    "@type": profile.kind === "partner" ? "Organization" : "Person",
    name: profile.display_name || profile.handle,
    alternateName: `@${profile.handle}`,
    identifier: profile.handle,
    url,
  };
  if (profile.tagline.trim()) entity.description = profile.tagline.trim();
  const image = absolute(profile.avatar_url);
  if (image) entity.image = image;
  if (sameAs.length) entity.sameAs = sameAs;
  if (profile.stars.count > 0) {
    entity.interactionStatistic = {
      "@type": "InteractionCounter",
      interactionType: "https://schema.org/LikeAction",
      userInteractionCount: profile.stars.count,
    };
  }
  return {
    "@context": "https://schema.org",
    "@type": "ProfilePage",
    url,
    ...(profile.facts.joined_at ? { dateCreated: profile.facts.joined_at } : {}),
    mainEntity: entity,
  };
}

/** JSON-LD safe inside a <script>: no `<` can close the tag early. */
export function jsonLdScript(data: Record<string, unknown>): string {
  return JSON.stringify(data).replace(/</g, "\\u003c");
}
