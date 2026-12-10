"use client";

/**
 * The partner hero: the facility card (signature of weeks served, the pod
 * emblem, its showcase badges and fleet) and, beside it, who the partner is,
 * whether it is protected and online, its path to core, and six figures from
 * what its hosts did. "Core" is said only while the partner is on core.
 */
import { useId, useState } from "react";
import Link from "next/link";
import { LayoutGrid, Share2, ShieldAlert, ShieldCheck, Star } from "lucide-react";
import { toast } from "sonner";
import { profileApi, type Pod, type PublicProfile } from "@/lib/profile-api";
import { useLocale } from "@/lib/locale";
import BadgeArt from "../BadgeArt";
import { profilePath, profileUrl } from "../format";
import { protectionView } from "../protection/shield";
import { SignatureArt, weeklyHours } from "../record/SignatureArt";
import { fmtMonthDay, fmtMonthYear, fmtNumber, useCountUp, useReducedMotion, type UiLocale } from "../record/kit";
import { useProfileRecord } from "../record/useProfileRecord";
import { usePlace } from "../AboutSection";
import type { Fleet } from "./fleet";
import { PartnerPath, isOnCore, reachedAt } from "./PartnerPath";

/** The design's seal: a ten-point scalloped rosette. */
const SEAL = (() => {
  let d = "";
  for (let i = 0; i <= 10; i++) {
    const a = (i / 10) * 2 * Math.PI - Math.PI / 2;
    const x = 12 + 9.6 * Math.cos(a);
    const y = 12 + 9.6 * Math.sin(a);
    if (!i) d += `M${x.toFixed(2)} ${y.toFixed(2)}`;
    else {
      const m = ((i - 0.5) / 10) * 2 * Math.PI - Math.PI / 2;
      d += ` Q${(12 + 13.4 * Math.cos(m)).toFixed(2)} ${(12 + 13.4 * Math.sin(m)).toFixed(2)} ${x.toFixed(2)} ${y.toFixed(2)}`;
    }
  }
  return `${d}Z`;
})();

function PodEmblem({ size, uid, small = false }: { size: number; uid: string; small?: boolean }) {
  const e = `pe-${uid}`;
  const m = `pm-${uid}`;
  return (
    <svg viewBox="0 0 120 120" width={size} height={size} aria-hidden="true" style={small ? { filter: "drop-shadow(0 0 8px rgba(155,109,255,0.6))" } : undefined}>
      <defs>
        <linearGradient id={e} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#7ff0ff" />
          <stop offset="0.55" stopColor="#9b6dff" />
          <stop offset="1" stopColor="#ffbf5e" />
        </linearGradient>
        <linearGradient id={m} x1="0" y1="0" x2="0.7" y2="1">
          <stop offset="0" stopColor="#26385c" />
          <stop offset="1" stopColor="#0a1222" />
        </linearGradient>
      </defs>
      {small ? (
        <>
          <path d="M60 15 L96 36 V84 L60 105 L24 84 V36 Z" fill={`url(#${m})`} stroke={`url(#${e})`} strokeWidth="8" strokeLinejoin="round" />
          <g fill="none" stroke={`url(#${e})`} strokeWidth="9" strokeLinecap="round">
            <path d="M42 50 H78" />
            <path d="M42 65 H78" />
            <path d="M42 80 H78" />
          </g>
        </>
      ) : (
        <>
          <circle cx="60" cy="60" r="57" fill="none" stroke={`url(#${e})`} strokeWidth="1.2" strokeDasharray="1.5 5" />
          <g fill={`url(#${m})`} stroke={`url(#${e})`} strokeWidth="2" strokeLinejoin="round">
            <path d="M24 44 C16 38 8 30 4 21 C6 38 12 50 24 58 Z" />
            <path d="M24 64 C16 62 9 56 5 48 C7 62 13 72 24 78 Z" />
            <path d="M96 44 C104 38 112 30 116 21 C114 38 108 50 96 58 Z" />
            <path d="M96 64 C104 62 111 56 115 48 C113 62 107 72 96 78 Z" />
          </g>
          <path d="M44 21 L48 7 L54 16 L60 3 L66 16 L72 7 L76 21 Z" fill={`url(#${e})`} />
          <path d="M60 15 L96 36 V84 L60 105 L24 84 V36 Z" fill={`url(#${m})`} stroke={`url(#${e})`} strokeWidth="3" strokeLinejoin="round" />
          <path d="M60 25 L87 41 V79 L60 95 L33 79 V41 Z" fill="none" stroke={`url(#${e})`} strokeOpacity="0.3" strokeWidth="1.2" />
          <g fill="none" stroke={`url(#${e})`} strokeWidth="5" strokeLinecap="round">
            <path d="M43 53 H77" />
            <path d="M43 65 H77" />
            <path d="M43 77 H77" />
          </g>
        </>
      )}
    </svg>
  );
}

interface Stat {
  key: string;
  v: string;
  unit?: string;
  k: string;
  q?: string;
  g: string;
  line: string;
  qc: string;
}

export function PartnerHero({ profile, pod, fleet, onLaunch }: { profile: PublicProfile; pod: Pod | null; fleet: Fleet | null; onLaunch: () => void }) {
  const { t, displayLocale } = useLocale();
  const locale = displayLocale as UiLocale;
  const pc = locale === "fr" ? "\u202f%" : "%";
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const reduce = useReducedMotion();
  const e = useCountUp(true);
  const { record } = useProfileRecord(profile.handle);
  const [stars, setStars] = useState(profile.stars);
  const [starring, setStarring] = useState(false);

  const obs = profile.partner?.observed ?? null;
  const onCore = isOnCore(profile.partner);
  const listedAt = reachedAt(profile.partner, "listed");
  const coreTag = t("profile.partner.path_core");
  const stats = profile.stats;
  const isOwner = profile.is_owner;

  // fleet line on the card: "256 × H100" when one model is most of it
  const topModel = fleet && fleet.models[0] && fleet.models[0][1] * 2 > fleet.counts.total ? fleet.models[0][0] : null;
  const topVram = topModel && pod ? (Object.values(pod.gpus).find((g) => g.model === topModel)?.vram_gb ?? null) : null;
  const gpuTotal = obs?.gpus ?? fleet?.counts.total ?? 0;
  const fleetLine = topModel
    ? t("profile.partner.fleet_model", { n: fmtNumber(gpuTotal, locale), model: topModel })
    : t("profile.partner.fleet_gpus", { n: fmtNumber(gpuTotal, locale) });

  const view = profile.protection ? protectionView(profile.protection) : null;
  const shield = view
    ? view.anyDue
      ? { due: true, label: t("profile.partner.shield_due", { n: view.ok }), tip: t("profile.partner.shield_tip_due", { n: view.due }) }
      : view.allOk
        ? { due: false, label: t("profile.partner.shield_ok"), tip: t("profile.partner.shield_tip_ok", { date: fmtMonthDay(view.checkedAt, locale) }) }
        : { due: false, label: t("profile.partner.shield_partial", { n: view.ok }), tip: t("profile.partner.shield_tip_partial") }
    : null;

  // Country first, then the region by name, the same way for every country.
  const place = usePlace(profile.facts.location, profile.viewer.signed_in, locale);
  const online = profile.presence.state === "online";

  const tilt = (ev: React.MouseEvent<HTMLDivElement>) => {
    if (reduce) return;
    const el = ev.currentTarget;
    const r = el.getBoundingClientRect();
    const x = (ev.clientX - r.left) / r.width;
    const y = (ev.clientY - r.top) / r.height;
    el.style.setProperty("--ry", `${((x - 0.5) * 16).toFixed(2)}deg`);
    el.style.setProperty("--rx", `${((0.5 - y) * 12).toFixed(2)}deg`);
    el.style.setProperty("--px", `${(x * 100).toFixed(1)}%`);
    el.style.setProperty("--py", `${(y * 100).toFixed(1)}%`);
  };
  const untilt = (ev: React.MouseEvent<HTMLDivElement>) => {
    const el = ev.currentTarget;
    ["--rx", "--ry", "--px", "--py"].forEach((k) => el.style.removeProperty(k));
  };

  const toggleStar = async () => {
    if (starring) return;
    setStarring(true);
    try {
      setStars(stars.starred_by_me ? await profileApi.unstar(profile.handle) : await profileApi.star(profile.handle));
    } catch {
      toast.error(t("profile.partner.star_failed"));
    } finally {
      setStarring(false);
    }
  };

  const share = async () => {
    const url = profile.share.url || profileUrl(profile.handle);
    try {
      await navigator.clipboard.writeText(url);
      toast.success(t("profile.share.copied"));
    } catch {
      toast.error(t("profile.partner.copy_failed"));
    }
  };

  const pct = (v: number, d: number) => fmtNumber(v * e, locale, d);
  const list: (Stat | null)[] = [
    gpuTotal > 0 || obs
      ? {
          key: "gpus",
          v: fmtNumber(Math.round(gpuTotal * e), locale),
          k: t("profile.partner.st_gpus"),
          q: topModel
            ? topVram
              ? t("profile.partner.q_model", { model: topModel, vram: fmtNumber(topVram, locale) })
              : topModel
            : obs
              ? t("profile.partner.q_verified", { n: fmtNumber(obs.gpus_verified, locale) })
              : undefined,
          g: "var(--pg-s-gpus)",
          line: "var(--pg-s-gpus-line)",
          qc: "var(--pg-ice)",
        }
      : null,
    fleet
      ? {
          key: "free",
          v: fmtNumber(fleet.counts.free, locale),
          k: t("profile.partner.st_available"),
          q: onCore
            ? t("profile.partner.q_on_core")
            : t(fleet.counts.machines === 1 ? "profile.partner.q_machines_one" : "profile.partner.q_machines", { n: fmtNumber(fleet.counts.machines, locale) }),
          g: "var(--pg-s-free)",
          line: "var(--pg-s-free-line)",
          qc: "var(--pg-green)",
        }
      : null,
    obs?.uptime_30d_pct != null
      ? {
          key: "uptime",
          v: `${pct(obs.uptime_30d_pct, 2)}${pc}`,
          k: t("profile.partner.st_uptime"),
          q:
            profile.facts.sla_target_pct != null
              ? t(obs.uptime_30d_pct >= profile.facts.sla_target_pct ? "profile.partner.q_above_sla" : "profile.partner.q_below_sla", {
                  pct: fmtNumber(profile.facts.sla_target_pct, locale, profile.facts.sla_target_pct % 1 ? 1 : 0),
                })
              : undefined,
          g: "var(--pg-s-uptime)",
          line: "var(--pg-s-uptime-line)",
          qc: "var(--pg-green)",
        }
      : null,
    obs
      ? (() => {
          const big = obs.hours_served >= 10_000;
          return {
            key: "hours",
            v: fmtNumber(Math.round((big ? obs.hours_served / 1000 : obs.hours_served) * e), locale),
            unit: big ? "K" : undefined,
            k: t("profile.partner.st_hours"),
            q: stats && stats.hours_served_7d > 0 ? t("profile.partner.q_week", { n: fmtNumber(Math.round(stats.hours_served_7d), locale) }) : undefined,
            g: "var(--pg-s-hours)",
            line: "var(--pg-s-hours-line)",
            qc: "var(--pg-lilac)",
          };
        })()
      : null,
    obs?.job_success_pct != null
      ? {
          key: "success",
          v: `${pct(obs.job_success_pct, 1)}${pc}`,
          k: t("profile.partner.st_success"),
          q: stats && stats.jobs_run > 0 ? t("profile.partner.q_jobs", { n: fmtNumber(stats.jobs_run, locale) }) : undefined,
          g: "var(--pg-s-success)",
          line: "var(--pg-s-success-line)",
          qc: "var(--pg-gold)",
        }
      : null,
    stats && stats.renters > 0
      ? {
          key: "renters",
          v: fmtNumber(Math.round(stats.renters * e), locale),
          k: t("profile.partner.st_renters"),
          q: t("profile.partner.q_back", { pct: Math.round((stats.repeat_renters / stats.renters) * 100) }),
          g: "var(--pg-s-renters)",
          line: "var(--pg-s-renters-line)",
          qc: "var(--pg-red)",
        }
      : null,
  ];
  const shown = list.filter((s): s is Stat => s !== null);
  const weeks = record ? weeklyHours(record.days) : [];
  const showcase = profile.showcase.filter((k) => profile.badges.some((b) => b.key === k && b.status === "earned")).slice(0, 3);
  const identity = profile.facts.identity_verified;

  return (
    <section className="pgx-pt-hero" aria-labelledby={`pgx-pt-name-${uid}`}>
      <div className="pgx-pt-holo-wrap">
        <div className="pgx-pt-holo" onMouseMove={tilt} onMouseLeave={untilt} data-testid="partner-card">
          <div className="pgx-pt-holo-in">
            {weeks.length ? (
              <SignatureArt values={weeks} variant="partner" size={394} style={{ position: "absolute", left: 0, top: 10 }} />
            ) : null}
            <div className="pgx-mono pgx-pt-holo-top">
              <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <svg viewBox="35.5 54 169 132" width="11.5" height="9" aria-hidden="true" style={{ display: "block" }}>
                  <path d="M56.5,54 L92.5,54 L122.9,102 L168.5,54 L204.5,54 L138,120 L183.6,186 L147.6,186 L117.2,138 L71.6,186 L35.5,186 L102,120 Z" fill="#f0f4fa" />
                </svg>
                {t("profile.partner.facility").toUpperCase()}
              </span>
              {profile.card_number ? <span>{t("profile.card.number", { n: profile.card_number })}</span> : null}
            </div>
            <span className="pgx-pt-emblem" role="img" aria-label={t("profile.partner.emblem")}>
              <PodEmblem size={150} uid={`${uid}a`} />
            </span>
            <div className="pgx-pt-holo-fade" />
            <div className="pgx-pt-holo-foot">
              <div>
                <div style={{ display: "flex", alignItems: "baseline", gap: 12 }}>
                  <span className="pgx-clip pgx-pt-pod">{t("profile.partner.pod")}</span>
                  <span className="pgx-mono pgx-pt-ent">{t("profile.partner.enterprise").toUpperCase()}</span>
                </div>
                <div className="pgx-mono pgx-pt-handle">
                  @{profile.handle}
                  {onCore ? ` · ${coreTag}` : null}
                </div>
              </div>
              <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between", gap: 12 }}>
                <div style={{ display: "flex", gap: 8 }}>
                  {showcase.map((k) => (
                    <BadgeArt key={k} badgeKey={k} size={48} label={t(`profile.badge.${k}.name`)} />
                  ))}
                </div>
                {gpuTotal > 0 ? (
                  <div style={{ textAlign: "right" }}>
                    <div className="pgx-mono" style={{ fontSize: 10, letterSpacing: "0.16em", color: "rgba(240,244,250,0.6)" }}>
                      {t("profile.partner.fleet_label").toUpperCase()}
                    </div>
                    <div style={{ fontSize: 15, fontWeight: 700, marginTop: 3 }}>{fleetLine}</div>
                  </div>
                ) : null}
              </div>
            </div>
            <span className="pgx-pt-foil" />
            <span className="pgx-pt-glare" />
          </div>
        </div>
      </div>

      <div className="pgx-pt-side">
        <div className="pgx-pt-tierline">
          <PodEmblem size={30} uid={`${uid}b`} small />
          <span className="pgx-clip pgx-pt-tier">{t("profile.partner.tier_line").toUpperCase()}</span>
          {onCore ? (
            <span className="pgx-mono pgx-pt-core" data-testid="partner-core">
              · {coreTag}
            </span>
          ) : null}
          {shield ? (
            <a href="#protection" className={`pgx-shchip pgx-tipw${shield.due ? " is-due" : ""}`} data-testid="partner-shield">
              {shield.due ? <ShieldAlert size={13} strokeWidth={2.2} aria-hidden="true" /> : <ShieldCheck size={13} strokeWidth={2.2} aria-hidden="true" />}
              {shield.label}
              <span className="pgx-tip" role="tooltip">
                {shield.tip}
              </span>
            </a>
          ) : null}
        </div>
        <div className="pgx-pt-name">
          <h1 id={`pgx-pt-name-${uid}`}>{profile.display_name || `@${profile.handle}`}</h1>
          {identity ? (
            <span className="pgx-tipw" tabIndex={0} style={{ outline: "none" }}>
              <svg width="40" height="40" viewBox="-1 -1 26 26" role="img" aria-label={t("profile.partner.verified")} style={{ filter: "drop-shadow(0 4px 14px rgba(56,219,255,0.5))" }}>
                <defs>
                  <linearGradient id={`seal-${uid}`} x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0" stopColor="#38dbff" />
                    <stop offset="1" stopColor="#9b6dff" />
                  </linearGradient>
                </defs>
                <path d={SEAL} fill={`url(#seal-${uid})`} />
                <path d="M7.6 12.3l3 3 5.8-6.2" fill="none" stroke="#ffffff" strokeWidth="2.3" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span className="pgx-tip" role="tooltip">
                {profile.facts.payouts_verified ? t("profile.partner.verified_tip_both") : t("profile.partner.verified_tip_identity")}
              </span>
            </span>
          ) : null}
        </div>
        <div className="pgx-mono pgx-pt-meta">
          {profile.presence.state !== "hidden" ? (
            <span className={`pgx-pt-online${online ? "" : " is-off"}`}>
              <i />
              {online ? t("profile.presence.online") : t("profile.presence.offline")}
            </span>
          ) : null}
          {place ? <span>{place}</span> : null}
          {listedAt ? <span>{t("profile.partner.since", { date: fmtMonthYear(listedAt, locale) })}</span> : null}
        </div>
        {profile.tagline ? <p className="pgx-pt-tagline">{profile.tagline}</p> : null}
        {profile.partner ? <PartnerPath partner={profile.partner} /> : null}

        <div className="pgx-pt-actions">
          {isOwner ? (
            <Link href="/dashboard/hosts" className="pgx-btn pgx-btn-pri">
              <LayoutGrid size={15} strokeWidth={2} aria-hidden="true" />
              {t("profile.partner.dashboard")}
            </Link>
          ) : (
            <button type="button" className="pgx-btn pgx-btn-pri" onClick={onLaunch}>
              {t("profile.partner.launch")}
            </button>
          )}
          {profile.viewer.can_star ? (
            <button
              type="button"
              className="pgx-btn pgx-btn-sec pgx-pt-star"
              aria-pressed={stars.starred_by_me}
              aria-label={stars.starred_by_me ? t("profile.partner.starred_aria") : t("profile.partner.star_aria")}
              onClick={toggleStar}
              disabled={starring}
            >
              <Star size={16} strokeWidth={2} aria-hidden="true" fill={stars.starred_by_me ? "currentColor" : "none"} />
              {stars.starred_by_me ? t("profile.partner.starred") : t("profile.partner.star")} · {fmtNumber(stars.count, locale)}
            </button>
          ) : !profile.viewer.signed_in ? (
            <Link href={`/login?redirect=${encodeURIComponent(profilePath(profile.handle))}`} className="pgx-btn pgx-btn-sec" aria-label={t("profile.partner.sign_in_to_star")}>
              <Star size={16} strokeWidth={2} aria-hidden="true" />
              {t("profile.partner.star")} · {fmtNumber(stars.count, locale)}
            </Link>
          ) : (
            <span className="pgx-btn pgx-btn-sec" style={{ cursor: "default" }}>
              <Star size={16} strokeWidth={2} aria-hidden="true" />
              {t("profile.partner.star")} · {fmtNumber(stars.count, locale)}
            </span>
          )}
          <button type="button" className="pgx-btn pgx-btn-sec" aria-label={t("profile.partner.share")} style={{ padding: "0 14px" }} onClick={share}>
            <Share2 size={16} strokeWidth={2} aria-hidden="true" />
          </button>
        </div>

        {shown.length ? (
          <div className="pgx-pt-stats" data-testid="partner-stats">
            {shown.map((s) => (
              <div key={s.key} className="pgx-lift pgx-pt-stat" style={{ borderLeftColor: s.line }} data-stat={s.key}>
                <div className="pgx-clip pgx-pt-stat-v" style={{ backgroundImage: s.g }}>
                  {s.v}
                  {s.unit ? <small>{s.unit}</small> : null}
                </div>
                <div className="pgx-mono pgx-pt-stat-k">{s.k}</div>
                {s.q ? (
                  <div className="pgx-mono pgx-pt-stat-q" style={{ color: s.qc }}>
                    {s.q}
                  </div>
                ) : null}
              </div>
            ))}
          </div>
        ) : null}
      </div>
    </section>
  );
}
