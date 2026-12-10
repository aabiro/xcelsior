import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { ImageResponse } from "next/og";
import type { PublicProfile } from "@/lib/profile-api";
import { createTranslator, getServerLocale } from "@/lib/i18n/server";
import {
  PUBLIC_PROFILE_REVALIDATE_SECONDS,
  fetchProfile,
  fetchPublicRecordMonths,
} from "@/lib/profile-server";
import { RANKS, badgeVisual, signatureContours, type BadgeKey } from "@/features/profile/badge-catalog";
import { countryLabel, fill, formatCount, formatMonth, formatPct } from "@/features/profile/format";
import {
  badgeSvg,
  cardFaceSvg,
  frameSvg,
  markSvg,
  pageBackgroundSvg,
  rankSvg,
  sealSvg,
  svgDataUri,
  withoutGsub,
} from "@/features/profile/share-card";

export const alt = "Xcelsior profile card";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

// The brand's own fonts and marks, read once: the request never changes them.
const BRAND = join(process.cwd(), "public", "brand-system");
const [geistMedium, geistSemiBold, geistExtraBold, geistMono, lockupSvg, markSource] = await Promise.all([
  readFile(join(BRAND, "Geist-Medium.ttf")),
  readFile(join(BRAND, "Geist-SemiBold.ttf")),
  readFile(join(BRAND, "Geist-ExtraBold.ttf")),
  readFile(join(BRAND, "GeistMono-Regular.ttf")),
  readFile(join(BRAND, "lockup-light.svg"), "utf8"),
  readFile(join(BRAND, "icon-gradient-tight.svg"), "utf8"),
]);
// The renderer cannot read Geist Mono's substitution table; the card does not need it.
const geistMonoForCard = withoutGsub(geistMono);
const X_PATH = /<path d="([^"]+)"/.exec(markSource)?.[1] ?? "";
// The design draws the lockup cropped to its ink (no padding), 140.4 × 21.
const LOCKUP_TIGHT = lockupSvg.replace(
  /viewBox="[^"]*" width="[^"]*" height="[^"]*"/,
  'viewBox="0 -146 1006.5 150.5" width="1006.5" height="150.5"',
);
const LOCKUP = `data:image/svg+xml;base64,${Buffer.from(LOCKUP_TIGHT, "utf8").toString("base64")}`;
const BACKGROUND = svgDataUri(pageBackgroundSvg(size.width, size.height));
const CARD_GLOW = svgDataUri(
  `<svg xmlns="http://www.w3.org/2000/svg" width="440" height="440"><defs><radialGradient id="a" cx="0.5" cy="0.5" r="0.5">` +
    `<stop offset="0" stop-color="#9b6dff" stop-opacity="0.45"/><stop offset="0.45" stop-color="#38dbff" stop-opacity="0.12"/>` +
    `<stop offset="0.68" stop-color="#38dbff" stop-opacity="0"/></radialGradient></defs><rect width="440" height="440" fill="url(#a)"/></svg>`,
);

const MONO = "Geist Mono";
const SANS = "Geist";
const MUTED = "#9aa7bd";

interface Props {
  params: Promise<{ handle: string }>;
}

function stat(value: string, unit: string, label: string, gradient: string) {
  return { value, unit, label, gradient };
}

export default async function Image({ params }: Props) {
  const { handle } = await params;
  const read = await fetchProfile(handle, { revalidate: PUBLIC_PROFILE_REVALIDATE_SECONDS });
  // Only a published profile has a share card; anything else is not found.
  if (read.kind !== "ok" || !read.profile.is_public) {
    return new Response("Not found", { status: 404, headers: { "cache-control": "public, max-age=60" } }) as ImageResponse;
  }
  const p: PublicProfile = read.profile;
  const locale = await getServerLocale();
  const t = createTranslator(locale);
  const up = (text: string) => text.toLocaleUpperCase(locale);
  const months = p.host ? await fetchPublicRecordMonths(p.handle) : [];
  const contours = signatureContours(months, p.handle);

  const tierName = p.tier ? t(`profile.tier.${p.tier}`) : null;
  const badgeTitle =
    p.title?.source === "badge" && badgeVisual(p.title.key) ? t(badgeVisual(p.title.key)!.titleKey) : null;
  const rank = p.tier ? RANKS[p.tier] : null;
  const verified = p.facts.identity_verified && (p.host ? p.facts.payouts_verified : true);
  // Country first, then the province or state by its ISO name, as the about section reads to a visitor.
  const place = p.facts.location
    ? [countryLabel(p.facts.location.country, locale), p.facts.location.subdivision_name ?? ""].filter(Boolean).join(" · ")
    : "";
  const since = fill(t("profile.card.since"), { date: formatMonth(p.facts.joined_at, locale) });
  const online = p.host ? p.host.online : p.presence.state === "online";
  const showPresence = p.host !== null || p.presence.state !== "hidden";

  const s = p.stats;
  const stats = s
    ? [
        s.uptime_30d_pct !== null
          ? stat(formatPct(s.uptime_30d_pct, locale), locale === "fr" ? " %" : "%", t("profile.stat.uptime"), "linear-gradient(100deg, #6ee7b7, #38dbff)")
          : null,
        stat(formatCount(s.hours_served, locale), "", t("profile.stat.hours"), "linear-gradient(100deg, #c9b2ff, #ff8fb8)"),
        stat(
          formatCount(s.clean_streak_days, locale),
          s.clean_streak_days === 1 ? t("profile.stat.day_unit") : t("profile.stat.days_unit"),
          t("profile.stat.streak"),
          "linear-gradient(100deg, #fff1b8, #ffbf5e, #ff9f43)",
        ),
      ].filter((x): x is ReturnType<typeof stat> => x !== null)
    : [];

  const showcase = p.showcase
    .filter((key) => p.badges.some((b) => b.key === key && b.status === "earned") && badgeVisual(key))
    .slice(0, 3) as BadgeKey[];
  const gpus = p.host ? (p.host.pod_count >= 2 ? p.host.pod_count : p.facts.gpus_verified) : 0;
  const rig =
    p.host && gpus > 0
      ? `${p.host.pod_count >= 2 ? t("profile.card.pod") : t("profile.card.rig")} · ${fill(t(gpus === 1 ? "profile.card.gpus_one" : "profile.card.gpus"), { n: gpus })}`
      : "";
  const name = p.display_name || p.handle;
  const nameSize = name.length > 9 ? Math.max(64, Math.round((124 * 9) / name.length)) : 124;
  const face = svgDataUri(
    cardFaceSvg({ backdrop: p.backdrop, contours, w: 294, h: 414, sig: { top: 6, size: 294 }, fade: 160 }),
  );

  return new ImageResponse(
    (
      <div
        style={{
          position: "relative",
          width: "100%",
          height: "100%",
          display: "flex",
          gap: 40,
          padding: "52px 64px 54px",
          color: "#f0f4fa",
          fontFamily: SANS,
        }}
      >
        <img src={BACKGROUND} width={1200} height={630} alt="" style={{ position: "absolute", left: 0, top: 0 }} />

        <div style={{ position: "relative", flex: 1, minWidth: 0, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <img src={LOCKUP} width={140.4} height={21} alt="Xcelsior" />
            <span style={{ fontFamily: MONO, fontSize: 13, letterSpacing: 1.6, color: MUTED }}>
              {up(`xcelsior.ca/@${p.handle}`)}
            </span>
          </div>

          <div style={{ display: "flex", flexDirection: "column" }}>
            {rank && tierName ? (
              <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                <img src={svgDataUri(rankSvg(p.tier!, 34, true))} width={34} height={34} alt="" />
                <span
                  style={{
                    fontSize: 18,
                    fontWeight: 800,
                    letterSpacing: 3.2,
                    backgroundImage: rank.text,
                    backgroundClip: "text",
                    color: "transparent",
                  }}
                >
                  {up(tierName)}
                </span>
                {badgeTitle ? (
                  <span style={{ fontFamily: MONO, fontSize: 13, letterSpacing: 2, color: MUTED }}>{`· ${up(badgeTitle)}`}</span>
                ) : null}
              </div>
            ) : null}
            {/* The renderer keeps the name's trailing letter-spacing in its box; the gap takes it back
                so the seal sits 20px from the last letter, as designed. */}
            <div style={{ display: "flex", alignItems: "center", gap: Math.max(4, Math.round(20 - nameSize * 0.12)), marginTop: 12 }}>
              <span style={{ fontSize: nameSize, fontWeight: 800, letterSpacing: -nameSize * 0.06, lineHeight: 0.9 }}>{name}</span>
              {verified ? (
                <img src={svgDataUri(sealSvg(54))} width={54} height={54} alt="" style={{ marginTop: 12 }} />
              ) : null}
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 20, marginTop: 18, fontFamily: MONO, fontSize: 14, letterSpacing: 1.4, color: MUTED }}>
              {showPresence ? (
                <span style={{ display: "flex", alignItems: "center", gap: 8, color: online ? "#34d399" : MUTED }}>
                  <span style={{ width: 8, height: 8, borderRadius: 8, background: online ? "#34d399" : MUTED }} />
                  {up(online ? t("profile.presence.online") : t("profile.presence.offline"))}
                </span>
              ) : null}
              {place ? <span>{up(place)}</span> : null}
              <span>{up(since)}</span>
            </div>
          </div>

          <div style={{ display: "flex", gap: 48 }}>
            {stats.map((x) => (
              <div key={x.label} style={{ display: "flex", flexDirection: "column" }}>
                <div
                  style={{
                    display: "flex",
                    alignItems: "baseline",
                    fontSize: 58,
                    // The design asks for 850; 800 is the heaviest Geist cut the card carries.
                    fontWeight: 800,
                    letterSpacing: -2.9,
                    lineHeight: 1,
                    backgroundImage: x.gradient,
                    backgroundClip: "text",
                    color: "transparent",
                  }}
                >
                  {x.value}
                  {x.unit ? <span style={{ fontSize: 26, letterSpacing: -0.5 }}>{x.unit}</span> : null}
                </div>
                <span style={{ fontFamily: MONO, fontSize: 12, letterSpacing: 1.7, color: MUTED, marginTop: 10 }}>{up(x.label)}</span>
              </div>
            ))}
          </div>
        </div>

        <div style={{ position: "relative", width: 330, display: "flex", alignItems: "center", justifyContent: "center" }}>
          <img src={CARD_GLOW} width={440} height={440} alt="" style={{ position: "absolute", left: -55, top: 52 }} />
          <div style={{ position: "relative", display: "flex", width: 300, height: 420, transform: "rotate(-5deg)" }}>
            <img src={svgDataUri(frameSvg(p.frame, 300, 420, 24))} width={300} height={420} alt="" style={{ position: "absolute", left: 0, top: 0 }} />
            <img src={face} width={294} height={414} alt="" style={{ position: "absolute", left: 3, top: 3, borderRadius: 21 }} />
            <div
              style={{
                position: "absolute",
                left: 21,
                right: 21,
                top: 19,
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                fontFamily: MONO,
                fontSize: 9.5,
                letterSpacing: 1.7,
                color: "rgba(240,244,250,0.85)",
              }}
            >
              <span style={{ display: "flex", alignItems: "center", gap: 7 }}>
                <img src={svgDataUri(markSvg(X_PATH, 10, 8, "#f0f4fa"))} width={10} height={8} alt="" />
                {up(p.host ? t("profile.card.host") : t("profile.card.member"))}
              </span>
              {p.card_number ? <span>{up(fill(t("profile.card.number"), { n: p.card_number }))}</span> : null}
            </div>
            {p.tier ? (
              <img src={svgDataUri(rankSvg(p.tier, 130))} width={130} height={130} alt="" style={{ position: "absolute", left: 85, top: 91 }} />
            ) : (
              <img src={svgDataUri(markSvg(X_PATH, 104, 81, "rgba(240,244,250,0.85)"))} width={104} height={81} alt="" style={{ position: "absolute", left: 98, top: 120 }} />
            )}
            <div style={{ position: "absolute", left: 21, right: 21, bottom: 21, display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ display: "flex", flexDirection: "column" }}>
                <span
                  style={{
                    fontSize: 30,
                    fontWeight: 800,
                    letterSpacing: -0.9,
                    lineHeight: 1,
                    ...(rank
                      ? { backgroundImage: rank.text, backgroundClip: "text", color: "transparent" }
                      : { color: "#f0f4fa" }),
                  }}
                >
                  {up(tierName ?? name)}
                </span>
                <span style={{ marginTop: 6, fontFamily: MONO, fontSize: 9.5, letterSpacing: 1.5, color: "rgba(240,244,250,0.75)" }}>
                  {up(`@${p.handle}`)}
                </span>
              </div>
              <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between", gap: 10 }}>
                <div style={{ display: "flex", gap: 6 }}>
                  {showcase.map((key) => (
                    <img key={key} src={svgDataUri(badgeSvg(key, 44))} width={44} height={44} alt="" />
                  ))}
                </div>
                {rig ? (
                  <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 14, fontWeight: 700 }}>
                    {verified ? (
                      <img src={svgDataUri(sealSvg(16))} width={16} height={16} alt="" />
                    ) : null}
                    {rig}
                  </div>
                ) : null}
              </div>
            </div>
          </div>
        </div>
      </div>
    ),
    {
      ...size,
      headers: { "cache-control": `public, max-age=${PUBLIC_PROFILE_REVALIDATE_SECONDS}` },
      fonts: [
        { name: SANS, data: geistMedium, weight: 500, style: "normal" },
        { name: SANS, data: geistSemiBold, weight: 600, style: "normal" },
        { name: SANS, data: geistExtraBold, weight: 800, style: "normal" },
        { name: MONO, data: geistMonoForCard, weight: 400, style: "normal" },
      ],
    },
  );
}
