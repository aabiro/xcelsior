"use client";

/**
 * The top of a profile: the holographic card, who this is, where and when,
 * the six figures, and what the viewer can do here. The owner edits the
 * profile in place; a visitor launches, messages, stars or shares.
 */
import { useId, useMemo, useRef, useState, type CSSProperties, type PointerEvent, type ReactNode } from "react";
import {
  ArrowRight,
  Globe,
  MessageSquare,
  PenLine,
  Plus,
  Rocket,
  Server,
  Share2,
  ShieldAlert,
  ShieldCheck,
  Star,
} from "lucide-react";
import { toast } from "sonner";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useLocale } from "@/lib/locale";
import { profileApi, type PublicProfile } from "@/lib/profile-api";
import { SITE_ASSETS } from "@/lib/brand-assets";

import BadgeArt from "@/features/profile/BadgeArt";
import RankArt from "@/features/profile/RankArt";
import EditStudio from "@/features/profile/EditStudio";
import { GithubIcon } from "@/features/profile/GithubIcon";
import { HuggingFaceIcon } from "@/features/profile/HuggingFaceIcon";
import { usePlace } from "@/features/profile/AboutSection";
import {
  BACKDROPS,
  FRAMES,
  SEAL_D,
  badgeVisual,
  rgba,
  signatureContours,
} from "@/features/profile/badge-catalog";
import {
  formatCount,
  formatDay,
  formatWholeMoney,
  isRecentlySeen,
  profileLinks,
  profilePath,
  type LinkKey,
} from "@/features/profile/format";
import { useMounted, useNow, useProgress, useReducedMotion } from "@/features/profile/motion";
import { agoText, badgeTitle, pctText, tf, tierName, type Translate } from "@/features/profile/text";
import { POD_LEVELS } from "@/features/profile/pod/rack";

/** The X mark from the official lockup, cropped to the glyph so it fills its box. */
const X_MARK_D =
  "M56.5,54 L92.5,54 L122.9,102 L168.5,54 L204.5,54 L138,120 L183.6,186 L147.6,186 L117.2,138 L71.6,186 L35.5,186 L102,120 Z";

const LINK_ICON: Record<LinkKey, typeof Globe> = { github: GithubIcon, huggingface: HuggingFaceIcon, website: Globe };

/** Where a host finishes payout setup, which is what verifies who they are (Stripe's identity check). */
const VERIFY_PATH = "/dashboard/earnings";

export interface ProfileHeroProps {
  profile: PublicProfile;
  /** The owner, viewing as themselves (not the visitor preview). */
  owner: boolean;
  /** The owner looking at what visitors see: actions show, but do nothing. */
  preview: boolean;
  /** Hours served per month, for the card's signature. */
  months: { month: string; hours: number }[];
  onProfileChange: (next: PublicProfile) => void;
  onShare: () => void;
  /** Present when the pod is on the page to launch from. */
  onLaunch?: () => void;
  /** Present when messaging is available: renders the composer inline. */
  renderComposer?: (close: () => void) => ReactNode;
  /** The pod section is on the page, so the Pod tag can link to it. */
  podOnPage: boolean;
}

// ── the card ──────────────────────────────────────────────────────────────

function ProfileCard({ profile, months, t, locale }: { profile: PublicProfile; months: ProfileHeroProps["months"]; t: Translate; locale: string }) {
  const reduced = useReducedMotion();
  const ref = useRef<HTMLDivElement>(null);
  const raw = useId();
  const uid = `pfc${raw.replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const contours = useMemo(() => signatureContours(months, profile.handle), [months, profile.handle]);
  const frame = FRAMES[profile.frame] ?? FRAMES.operator;
  const backdrop = BACKDROPS[profile.backdrop] ?? BACKDROPS.grid;
  const showcase = profile.showcase.filter(
    (key) => badgeVisual(key) && profile.badges.some((b) => b.key === key && b.status === "earned"),
  );
  const host = profile.host;
  const pod = host && host.pod_count >= POD_LEVELS[0];
  const gpus = host ? (pod ? host.pod_count : profile.facts.gpus_verified) : 0;
  const name = profile.display_name || profile.handle;

  const tilt = (e: PointerEvent<HTMLDivElement>) => {
    if (reduced || e.pointerType !== "mouse" || !ref.current) return;
    const r = ref.current.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width;
    const y = (e.clientY - r.top) / r.height;
    ref.current.style.setProperty("--ry", `${((x - 0.5) * 16).toFixed(2)}deg`);
    ref.current.style.setProperty("--rx", `${((0.5 - y) * 12).toFixed(2)}deg`);
    ref.current.style.setProperty("--px", `${(x * 100).toFixed(1)}%`);
    ref.current.style.setProperty("--py", `${(y * 100).toFixed(1)}%`);
  };
  const untilt = () => {
    for (const k of ["--rx", "--ry", "--px", "--py"]) ref.current?.style.removeProperty(k);
  };

  return (
    <div
      ref={ref}
      className="pf-holo"
      role="img"
      data-tour="card"
      aria-label={tf(t, "profile.card.aria", { name })}
      onPointerMove={tilt}
      onPointerLeave={untilt}
      style={{ background: frame.bg, ["--pf-frame-glow" as string]: rgba(frame.glow, 0.35) } as CSSProperties}
    >
      <div className="pf-face" style={{ background: backdrop.bg }} aria-hidden="true">
        {contours.length ? (
          <svg className="pf-face__sig" viewBox="0 0 300 300">
            <defs>
              <linearGradient id={`${uid}s`} x1="0" y1="0" x2="300" y2="300" gradientUnits="userSpaceOnUse">
                <stop offset="0" stopColor="#7ff0ff" />
                <stop offset="0.5" stopColor="#b69cff" />
                <stop offset="1" stopColor="#ffb4a0" />
              </linearGradient>
            </defs>
            {contours.map((c, i) => (
              <path key={i} d={c.d} fill="none" stroke={`url(#${uid}s)`} strokeOpacity={c.opacity} strokeWidth={c.width} />
            ))}
          </svg>
        ) : null}
        <div className="pf-face__top pf-mono">
          <span>
            <svg className="pf-face__x" viewBox="35.5 54 169 132" aria-hidden="true">
              <path d={X_MARK_D} fill="#f0f4fa" />
            </svg>
            {host ? t("profile.card.host") : t("profile.card.member")}
          </span>
          {profile.card_number ? <span>{tf(t, "profile.card.number", { n: profile.card_number })}</span> : null}
        </div>
        <div className="pf-face__emblem">
          {profile.tier ? (
            <RankArt tier={profile.tier} emblem size={142} />
          ) : profile.avatar_url ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img className="pf-face__avatar" src={profile.avatar_url} alt="" />
          ) : (
            // eslint-disable-next-line @next/next/no-img-element
            <img className="pf-face__mark" src={SITE_ASSETS.iconWhite} alt="" />
          )}
        </div>
        <div className="pf-face__fade" />
        <div className="pf-face__bottom">
          <div>
            <div
              className={
                profile.tier
                  ? `pf-face__tier pf-clip pf-tier-text--${profile.tier}`
                  : "pf-face__tier pf-face__tier--plain"
              }
            >
              {profile.tier ? tierName(t, profile.tier) : name}
            </div>
            <div className="pf-face__handle pf-mono">
              @{profile.handle}
              {profile.title?.source === "badge" ? ` · ${badgeTitle(t, profile.title.key)}` : ""}
            </div>
          </div>
          <div className="pf-face__row">
            <div className="pf-face__badges">
              {showcase.map((key) => (
                <BadgeArt key={key} badgeKey={key} size={48} />
              ))}
            </div>
            {host && gpus > 0 ? (
              <div className="pf-face__rig">
                <div className="pf-face__rig-k pf-mono">{pod ? t("profile.card.pod") : t("profile.card.rig")}</div>
                <div className="pf-face__rig-v">
                  {tf(t, gpus === 1 ? "profile.card.gpus_one" : "profile.card.gpus", { n: formatCount(gpus, locale) })}
                </div>
              </div>
            ) : null}
          </div>
        </div>
        <span className="pf-foil" />
        <span className="pf-glare" />
      </div>
    </div>
  );
}

// ── the six figures ───────────────────────────────────────────────────────

interface StatView {
  key: string;
  cls: string;
  value: number | null;
  format: (n: number) => string;
  unit?: string;
  label: string;
  note?: string;
  noteMuted?: boolean;
}

function Stats({ stats, t, locale, owner, showEarnings }: {
  stats: NonNullable<PublicProfile["stats"]>;
  t: Translate;
  locale: string;
  owner: boolean;
  showEarnings: boolean;
}) {
  const mounted = useMounted();
  const k = useProgress(mounted);
  const count = (n: number) => formatCount(n, locale);
  const pct = (n: number) => pctText(t, n, locale);
  const s = stats;
  const earned = s.earned_micros !== null;
  const renters: StatView = {
    key: "renters",
    cls: earned ? "cyan" : "gold",
    value: s.renters,
    format: count,
    label: t("profile.stat.renters"),
    note: s.renters > 0 ? tf(t, "profile.stat.came_back", { pct: pctText(t, (100 * s.repeat_renters) / s.renters, locale, 0) }) : undefined,
  };
  const list: StatView[] = [
    {
      key: "uptime",
      cls: "uptime",
      value: s.uptime_30d_pct,
      format: pct,
      label: t("profile.stat.uptime"),
      note:
        s.uptime_30d_pct !== null && s.sla_target_pct !== null
          ? tf(t, s.uptime_30d_pct >= s.sla_target_pct ? "profile.stat.uptime_above" : "profile.stat.uptime_below", {
              pct: pct(s.sla_target_pct),
            })
          : undefined,
    },
    {
      key: "success",
      cls: "success",
      value: s.job_success_pct,
      format: pct,
      label: t("profile.stat.success"),
      note: s.success_top_pct !== null ? tf(t, "profile.stat.success_top", { pct: pctText(t, s.success_top_pct, locale, 0) }) : undefined,
    },
    {
      key: "hours",
      cls: "hours",
      value: s.hours_served,
      format: count,
      label: t("profile.stat.hours"),
      note: s.hours_served_7d > 0 ? tf(t, "profile.stat.this_week", { n: count(s.hours_served_7d) }) : undefined,
    },
    earned
      ? {
          key: "earned",
          cls: "gold",
          value: s.earned_micros,
          format: (n) => formatWholeMoney(n, locale),
          label: t("profile.stat.earned"),
          note:
            owner && !showEarnings
              ? t("profile.stat.only_you")
              : s.earned_7d_micros
                ? tf(t, "profile.stat.this_week", { n: formatWholeMoney(s.earned_7d_micros, locale) })
                : undefined,
        }
      : renters,
    {
      key: "streak",
      cls: "streak",
      value: s.clean_streak_days,
      format: count,
      unit: s.clean_streak_days === 1 ? t("profile.stat.day_unit") : t("profile.stat.days_unit"),
      label: t("profile.stat.streak"),
      note: tf(t, "profile.stat.best", { n: count(s.best_streak_days) }),
    },
    earned
      ? renters
      : {
          key: "jobs",
          cls: "cyan",
          value: s.jobs_run,
          format: count,
          label: t("profile.stat.jobs"),
          note: s.jobs_7d > 0 ? tf(t, "profile.stat.this_week", { n: count(s.jobs_7d) }) : undefined,
        },
  ];

  return (
    <div className="pf-stats">
      {list.map((x) => (
        <div key={x.key} className={`pf-stat pf-stat--${x.cls} pf-lift`} data-testid={`stat-${x.key}`}>
          <div className="pf-stat__v pf-clip">
            {x.value === null ? "–" : x.format(x.key === "uptime" || x.key === "success" ? x.value * k : Math.round(x.value * k))}
            {x.value !== null && x.unit ? <span className="pf-stat__u">{x.unit}</span> : null}
          </div>
          <div className="pf-stat__k pf-mono">{x.label}</div>
          {x.value === null ? (
            <div className="pf-stat__q pf-stat__q--muted pf-mono">{t("profile.stat.no_data")}</div>
          ) : x.note ? (
            <div className={`pf-stat__q pf-mono${x.noteMuted ? " pf-stat__q--muted" : ""}`}>{x.note}</div>
          ) : null}
        </div>
      ))}
    </div>
  );
}

/** The six figures of a host's hero, in their order, with their colours. */
const TRACE_STATS = [
  ["uptime", "profile.stat.uptime"],
  ["success", "profile.stat.success"],
  ["hours", "profile.stat.hours"],
  ["gold", "profile.stat.earned"],
  ["streak", "profile.stat.streak"],
  ["cyan", "profile.stat.renters"],
] as const;

/**
 * The owner of an account with no machine sees where a host's figures go, as
 * faint traces, with one line on what fills them and a way to start. Without
 * them the hero stopped short beside the card and read as broken (owner,
 * 2026-12-09). Visitors see none of it.
 */
function StatTraces({ t }: { t: Translate }) {
  return (
    <div className="pf-traces" data-testid="stat-traces" data-tour="start">
      <div className="pf-stats pf-stats--trace" aria-hidden="true">
        {TRACE_STATS.map(([cls, label], i) => (
          <div key={cls} className={`pf-stat pf-stat--${cls} pf-stat--trace`} style={{ "--i": i } as CSSProperties}>
            <span className="pf-trace pf-trace--v" />
            <div className="pf-stat__k pf-mono">{t(label)}</div>
            <span className="pf-trace pf-trace--q" />
          </div>
        ))}
      </div>
      <p className="pf-traces__say">{t("profile.ahead.say")}</p>
      <Link href="/dashboard/hosting" className="pf-btn pf-btn--pri pf-mono pf-traces__go">
        {t("profile.ahead.start")}
        <ArrowRight size={16} aria-hidden="true" />
      </Link>
    </div>
  );
}

// ── the hero ──────────────────────────────────────────────────────────────

export default function ProfileHero({
  profile,
  owner,
  preview,
  months,
  onProfileChange,
  onShare,
  onLaunch,
  renderComposer,
  podOnPage,
}: ProfileHeroProps) {
  const { t: rawT, displayLocale } = useLocale();
  const t = rawT as Translate;
  const locale = displayLocale;
  const router = useRouter();
  const now = useNow();
  const [editing, setEditing] = useState(false);
  const [composing, setComposing] = useState(false);
  const [stars, setStars] = useState(profile.stars);
  const [popped, setPopped] = useState(0);
  const [starBusy, setStarBusy] = useState(false);
  const [lastHandle, setLastHandle] = useState(profile.handle);
  const [lastPreview, setLastPreview] = useState(preview);
  if (lastHandle !== profile.handle || lastPreview !== preview) {
    // A new profile, or the owner leaving the visitor preview: a star pressed there was never saved.
    setLastHandle(profile.handle);
    setLastPreview(preview);
    setStars(profile.stars);
    setPopped(0);
  }

  const host = profile.host;
  const name = profile.display_name || profile.handle;
  const viewer = profile.viewer;
  const place = usePlace(profile.facts.location, viewer.signed_in, locale);

  // presence: "Show when I'm online" off hides the line, the machine's too (owner, 2026-12-10)
  let presence: { cls: string; text: string; pulse: boolean; tip?: string } | null = null;
  if (profile.presence.state === "hidden") {
    presence = null;
  } else if (host) {
    if (host.online) {
      presence = host.hold
        ? { cls: "hold", pulse: true, text: `${t("profile.presence.online")} · ${t("profile.presence.no_new_jobs")}`, tip: t("profile.presence.hold_tip") }
        : {
            cls: "online",
            pulse: true,
            // With no verified GPU racked there is nothing to be in use: the line just says online.
            text:
              host.free_gpus > 0
                ? `${t("profile.presence.online")} · ${tf(t, host.free_gpus === 1 ? "profile.presence.free_one" : "profile.presence.free_many", { n: host.free_gpus })}`
                : host.pod_count > 0
                  ? `${t("profile.presence.online")} · ${t("profile.presence.all_busy")}`
                  : t("profile.presence.online"),
          };
    } else {
      const when = agoText(t, host.last_report_at, now);
      presence = {
        cls: now !== null && isRecentlySeen(host.last_report_at, now) ? "recent" : "away",
        pulse: false,
        text: when ? `${t("profile.presence.offline")} · ${tf(t, "profile.presence.last_seen", { when })}` : t("profile.presence.offline"),
      };
    }
  } else if (profile.presence.state === "online") {
    presence = { cls: "online", pulse: true, text: t("profile.presence.online") };
  } else if (profile.presence.state === "offline") {
    const when = agoText(t, profile.presence.last_seen_at, now);
    presence = {
      cls: now !== null && isRecentlySeen(profile.presence.last_seen_at, now) ? "recent" : "away",
      pulse: false,
      text: when ? tf(t, "profile.presence.last_seen", { when }) : t("profile.presence.offline"),
    };
  }

  // protection chip
  const layers = profile.protection?.layers ?? [];
  const ok = layers.filter((l) => l.status === "ok").length;
  const due = layers.filter((l) => l.status === "due").length;
  const shield = profile.protection && layers.length
    ? due > 0
      ? { cls: "due", label: tf(t, "profile.shield.due", { n: ok, total: layers.length }), tip: tf(t, "profile.shield.tip_due", { n: due, total: layers.length }) }
      : ok === layers.length
        ? {
            cls: "ok",
            label: tf(t, "profile.shield.ok", { n: ok, total: layers.length }),
            tip: (() => {
              const when = agoText(t, profile.protection?.checked_at, now);
              return when ? tf(t, "profile.shield.tip_ok", { when }) : undefined;
            })(),
          }
        : { cls: "pending", label: tf(t, "profile.shield.pending", { n: ok, total: layers.length }), tip: t("profile.shield.tip_pending") }
    : null;

  const verified = profile.facts.identity_verified && (host ? profile.facts.payouts_verified : true);
  const links = profileLinks(profile.links);
  const titleText = profile.title?.source === "badge" ? badgeTitle(t, profile.title.key) : null;

  const toggleStar = async () => {
    if (starBusy) return;
    if (preview) {
      // The owner's "As a visitor" view: the star answers as it would for a visitor, saved nowhere.
      const next = { count: stars.count + (stars.starred_by_me ? -1 : 1), starred_by_me: !stars.starred_by_me };
      setStars(next);
      if (next.starred_by_me) setPopped((n) => n + 1);
      return;
    }
    if (!viewer.signed_in) {
      router.push(`/login?redirect=${encodeURIComponent(profilePath(profile.handle))}`);
      return;
    }
    if (!viewer.can_star) return;
    const before = stars;
    const next = { count: before.count + (before.starred_by_me ? -1 : 1), starred_by_me: !before.starred_by_me };
    setStars(next);
    if (next.starred_by_me) setPopped((n) => n + 1);
    setStarBusy(true);
    try {
      const saved = before.starred_by_me ? await profileApi.unstar(profile.handle) : await profileApi.star(profile.handle);
      setStars(saved);
    } catch {
      setStars(before);
      toast.error(t("profile.action.star_failed"));
    } finally {
      setStarBusy(false);
    }
  };

  const starDisabled = !preview && viewer.signed_in && !viewer.can_star;
  // The owner's "As a visitor" preview shows the buttons as a visitor sees
  // them, without a tooltip on each saying so (owner, 2026-12-09).
  const starTip = preview ? null : viewer.blocked ? t("profile.action.blocked_tip") : t("profile.action.star_tip");
  const messageDisabled = preview || (viewer.signed_in && !viewer.can_message);
  const messageTip = preview ? null : viewer.blocked ? t("profile.action.blocked_tip") : t("profile.action.no_messages_tip");

  return (
    <section aria-label={name}>
      <div className="pf-hero">
        <ProfileCard profile={profile} months={months} t={t} locale={locale} />

        <div className="pf-who">
          {profile.tier || shield || (host && host.pod_count >= POD_LEVELS[0]) ? (
            <div className="pf-tierline">
              {profile.tier ? (
                <>
                  <RankArt tier={profile.tier} compact size={30} className="pf-rank-mark" />
                  <span className={`pf-tierline__name pf-clip pf-tier-text--${profile.tier}`}>{tierName(t, profile.tier)}</span>
                </>
              ) : null}
              {titleText ? <span className="pf-tierline__title pf-mono">· {titleText}</span> : null}
              {host && host.pod_count >= POD_LEVELS[0] ? (
                podOnPage ? (
                  <a href="#pod" className="pf-podtag pf-tipw pf-mono">
                    <Server size={13} strokeWidth={2.2} aria-hidden="true" />
                    {tf(t, "profile.pod.tag", { n: host.pod_count })}
                    <span className="pf-tip" role="tooltip">{tf(t, "profile.pod.tip", { n: host.pod_count })}</span>
                  </a>
                ) : (
                  <span className="pf-podtag pf-tipw pf-mono" tabIndex={0}>
                    <Server size={13} strokeWidth={2.2} aria-hidden="true" />
                    {tf(t, "profile.pod.tag", { n: host.pod_count })}
                    <span className="pf-tip" role="tooltip">{tf(t, "profile.pod.tip", { n: host.pod_count })}</span>
                  </span>
                )
              ) : null}
              {shield ? (
                <a href="#protection" className={`pf-shchip pf-shchip--${shield.cls} pf-tipw pf-mono`} data-testid="protection-chip">
                  {shield.cls === "ok" ? (
                    <ShieldCheck size={13} strokeWidth={2.2} aria-hidden="true" />
                  ) : (
                    <ShieldAlert size={13} strokeWidth={2.2} aria-hidden="true" />
                  )}
                  {shield.label}
                  {shield.tip ? <span className="pf-tip" role="tooltip">{shield.tip}</span> : null}
                </a>
              ) : null}
            </div>
          ) : null}

          <div className="pf-nameline">
            <h1 className="pf-name">{name}</h1>
            {verified ? (
              <span className="pf-seal pf-tipw" tabIndex={0}>
                <svg width="42" height="42" viewBox="-1 -1 26 26" role="img" aria-label={t(host ? "profile.seal.host" : "profile.seal.member")}>
                  <defs>
                    <linearGradient id="pf-seal-g" x1="0" y1="0" x2="1" y2="1">
                      <stop offset="0" stopColor="#38dbff" />
                      <stop offset="1" stopColor="#9b6dff" />
                    </linearGradient>
                  </defs>
                  <path d={SEAL_D} fill="url(#pf-seal-g)" />
                  <path d="M7.6 12.3l3 3 5.8-6.2" fill="none" stroke="#ffffff" strokeWidth={2.3} strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                <span className="pf-tip" role="tooltip">
                  {t(host ? "profile.seal.host" : "profile.seal.member")} · {t(host ? "profile.seal.tip_host" : "profile.seal.tip_member")}
                </span>
              </span>
            ) : owner && host ? (
              // The owner sees where the seal goes and what earns it; visitors see nothing.
              <Link href={VERIFY_PATH} className="pf-seal pf-seal--off pf-tipw" data-testid="seal-off">
                <svg width="42" height="42" viewBox="-1 -1 26 26" role="img" aria-label={t("profile.seal.off")}>
                  <path d={SEAL_D} fill="none" stroke="currentColor" strokeWidth={1.4} strokeDasharray="2.2 2" />
                  <path d="M7.6 12.3l3 3 5.8-6.2" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                <span className="pf-tip pf-tip--wrap" role="tooltip">
                  {t("profile.seal.off_tip")}
                </span>
              </Link>
            ) : null}
          </div>
          <p className="pf-handle pf-mono" data-testid="handle">
            @{profile.handle}
          </p>

          <div className="pf-meta pf-mono">
            {presence ? (
              <span className={`pf-presence pf-presence--${presence.cls}${presence.tip ? " pf-tipw" : ""}`} tabIndex={presence.tip ? 0 : undefined} data-testid="presence">
                <span className={`pf-presence__dot${presence.pulse ? " pf-pulse" : ""}`} aria-hidden="true" />
                {presence.text}
                {presence.tip ? <span className="pf-tip pf-tip--wrap" role="tooltip">{presence.tip}</span> : null}
              </span>
            ) : null}
            {place ? <span>{place}</span> : null}
            <span>{tf(t, "profile.joined", { date: formatDay(profile.facts.joined_at, locale) })}</span>
          </div>

          {profile.tagline.trim() ? <p className="pf-tagline">{profile.tagline}</p> : null}

          {links.length || owner ? (
            <div className="pf-links" aria-label={t("profile.links.label")}>
              {links.map((l) => {
                const Icon = LINK_ICON[l.key];
                return (
                  <a key={l.key} href={l.href} className="pf-lnk" rel="noopener noreferrer nofollow me" target="_blank">
                    <Icon size={16} strokeWidth={1.8} aria-hidden="true" />
                    <span className="pf-lnk__t">{l.text}</span>
                  </a>
                );
              })}
              {owner && !links.length ? (
                <button type="button" className="pf-lnk pf-lnk--add pf-mono" onClick={() => setEditing(true)}>
                  <Plus size={15} aria-hidden="true" />
                  {t("profile.links.add")}
                </button>
              ) : null}
            </div>
          ) : null}

          <div className="pf-actions">
            {!owner ? (
              <>
                {onLaunch && host ? (
                  <button
                    type="button"
                    className="pf-btn pf-btn--pri"
                    aria-disabled={preview || undefined}
                    onClick={() => !preview && onLaunch()}
                    data-testid="launch"
                  >
                    <Rocket size={15} strokeWidth={2.2} aria-hidden="true" />
                    {t("profile.action.launch")}
                  </button>
                ) : null}
                {renderComposer ? (
                  <button
                    type="button"
                    className={`pf-btn pf-btn--sec${messageDisabled && messageTip ? " pf-tipw" : ""}`}
                    aria-expanded={composing}
                    aria-disabled={messageDisabled || undefined}
                    onClick={() => !messageDisabled && setComposing((v) => !v)}
                    data-testid="message"
                  >
                    <MessageSquare size={15} aria-hidden="true" />
                    {t("profile.action.message")}
                    {messageDisabled && messageTip ? <span className="pf-tip" role="tooltip">{messageTip}</span> : null}
                  </button>
                ) : null}
                <button
                  type="button"
                  className={`pf-btn pf-btn--sec pf-star${starTip ? " pf-tipw" : ""}`}
                  aria-pressed={stars.starred_by_me}
                  aria-disabled={starDisabled || undefined}
                  onClick={toggleStar}
                  data-testid="star"
                >
                  <span key={popped} className={`pf-star__icon${popped && stars.starred_by_me ? " pf-pop" : ""}`}>
                    <Star size={16} fill={stars.starred_by_me ? "currentColor" : "none"} aria-hidden="true" />
                  </span>
                  {/* Three flex items, so the gap (not a space) sets each side of the dot, as drawn. */}
                  <span>{stars.starred_by_me ? t("profile.action.starred") : t("profile.action.star")}</span>{" "}
                  <span>·</span> <span>{formatCount(stars.count, locale)}</span>
                  {popped > 0 && stars.starred_by_me ? (
                    <span key={`p${popped}`} className="pf-star__plus pf-mono is-on" aria-hidden="true">
                      +1
                    </span>
                  ) : null}
                  {starTip ? <span className="pf-tip" role="tooltip">{starTip}</span> : null}
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className={`pf-btn pf-btn--sec${editing ? " is-on" : ""}`}
                  aria-expanded={editing}
                  aria-controls="pf-studio"
                  onClick={() => setEditing((v) => !v)}
                  data-testid="edit"
                  data-tour="edit"
                >
                  <PenLine size={15} aria-hidden="true" />
                  {t("profile.action.edit")}
                </button>
                <span className="pf-starcount pf-tipw pf-mono" tabIndex={0} data-testid="star-count">
                  <Star size={15} fill="currentColor" aria-hidden="true" />
                  {tf(t, stars.count === 1 ? "profile.action.stars_one" : "profile.action.stars", { n: formatCount(stars.count, locale) })}
                  <span className="pf-tip pf-tip--wrap" role="tooltip">
                    {t("profile.action.stars_owner_tip")}
                  </span>
                </span>
              </>
            )}
            <button
              type="button"
              className="pf-btn pf-btn--sec pf-btn--icon"
              aria-label={t("profile.action.share")}
              onClick={onShare}
              data-testid="share"
              data-tour="share"
            >
              <Share2 size={16} aria-hidden="true" />
            </button>
          </div>

          {composing && renderComposer && !messageDisabled ? (
            <div className="pf-composer pf-fa">{renderComposer(() => setComposing(false))}</div>
          ) : null}

          {profile.stats ? (
            <Stats stats={profile.stats} t={t} locale={locale} owner={owner} showEarnings={profile.show_earnings} />
          ) : owner && profile.road_ahead ? (
            <StatTraces t={t} />
          ) : null}
        </div>
      </div>

      {owner && editing ? <EditStudio profile={profile} onProfileChange={onProfileChange} onDone={() => setEditing(false)} /> : null}
    </section>
  );
}

export { ProfileHero };
