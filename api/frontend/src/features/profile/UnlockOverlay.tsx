"use client";

/**
 * The moment a host reaches a new tier: shown once, to the owner, the first
 * time they open their profile after the ladder moved up. The tier this
 * browser last saw is kept per handle; a first visit only records it.
 */
import { useCallback, useEffect, useId, useState, useSyncExternalStore, type CSSProperties } from "react";
import { Lock, RotateCcw, Share2, X } from "lucide-react";
import { useLocale } from "@/lib/locale";
import type { PublicProfile, TierKey } from "@/lib/profile-api";
import RankArt from "@/features/profile/RankArt";
import BadgeArt from "@/features/profile/BadgeArt";
import { Perk } from "@/features/profile/JourneySection";
import { RANK_SHIELD, RANKS, ROAD, rgba } from "@/features/profile/badge-catalog";
import { TIER_ORDER, formatCount, tierRank } from "@/features/profile/format";
import { useReducedMotion } from "@/features/profile/motion";
import { bpsText, pctText, tf, tierDistance, tierName, type Translate } from "@/features/profile/text";

export const TIER_SEEN_KEY = "xcelsior-profile-tier:";

const PARTICLE_COLOURS = ["#ffd27a", "#fff1b8", "#7ff0ff", "#c9b2ff", "#ff8f8f", "#ffffff"];
const PARTICLES = Array.from({ length: 18 }, (_, i) => ({
  a: i * 20 + (i % 2) * 7,
  s: 3 + (i % 3) * 2,
  r: i % 3 === 1 ? "1px" : "50%",
  c: PARTICLE_COLOURS[i % 6],
  d: 1750 + (i % 4) * 50,
}));

/**
 * The tier this browser last saw for `handle`, and records `tier` as seen.
 * Returns the earlier tier when `tier` is above it; null otherwise, on a first
 * visit, and when storage is unavailable.
 */
export function recordTierSeen(handle: string, tier: TierKey): TierKey | null {
  try {
    const key = `${TIER_SEEN_KEY}${handle}`;
    const before = window.localStorage.getItem(key);
    window.localStorage.setItem(key, tier);
    if (before && tierRank(before) >= 0 && tierRank(tier) > tierRank(before)) return before as TierKey;
  } catch {
    // Private windows and blocked storage: no unlock moment, nothing breaks.
  }
  return null;
}

/** The road's badge just before a tier, shown seating into the crest when it is earned. */
function badgeBefore(tier: TierKey): string | null {
  const at = ROAD.findIndex((s) => "gate" in s && s.gate === tier);
  const stop = at > 0 ? ROAD[at - 1] : null;
  return stop && "badge" in stop ? stop.badge : null;
}

function useCountUp(from: number, to: number, delayMs: number, durationMs: number, run: boolean): number {
  const [value, setValue] = useState(run ? from : to);
  useEffect(() => {
    if (!run) return;
    let raf = 0;
    let t0 = 0;
    const timer = setTimeout(() => {
      const step = (now: number) => {
        if (!t0) t0 = now;
        const x = Math.min(1, (now - t0) / durationMs);
        setValue(from + (to - from) * (1 - Math.pow(1 - x, 3)));
        if (x < 1) raf = requestAnimationFrame(step);
      };
      raf = requestAnimationFrame(step);
    }, delayMs);
    return () => {
      clearTimeout(timer);
      cancelAnimationFrame(raf);
    };
  }, [from, to, delayMs, durationMs, run]);
  return run ? value : to;
}

function UnlockStage({
  profile,
  from,
  tier,
  motion,
  onClose,
  onShare,
  onReplay,
}: {
  profile: PublicProfile;
  from: TierKey;
  tier: TierKey;
  motion: boolean;
  onClose: () => void;
  onShare: () => void;
  onReplay: () => void;
}) {
  const { t: rawT, displayLocale: locale } = useLocale();
  const t = rawT as Translate;
  const raw = useId();
  const uid = `pfu${raw.replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const steps = profile.ladder?.steps ?? [];
  const step = steps.find((s) => s.key === tier) ?? null;
  const before = steps.find((s) => s.key === from) ?? null;
  const nextStep = steps.find((s) => s.status === "next") ?? null;
  const r = RANKS[tier];
  const seat = badgeBefore(tier);
  const seatEarned = seat ? profile.badges.some((b) => b.key === seat && b.status === "earned") : false;
  const keepsTo = step?.keeps_bps ?? null;
  const keepsFrom = before?.keeps_bps ?? keepsTo;
  const keeps = useCountUp(keepsFrom ?? 0, keepsTo ?? 0, 2400, 900, motion && keepsTo !== null);
  const s = profile.stats;
  const facts = [
    s && s.jobs_run > 0 ? tf(t, "profile.unlock.jobs", { n: formatCount(s.jobs_run, locale) }) : "",
    s && s.job_success_pct !== null ? tf(t, "profile.unlock.success", { pct: pctText(t, s.job_success_pct, locale) }) : "",
    s && s.clean_streak_days > 0 ? tf(t, "profile.unlock.clean", { n: formatCount(s.clean_streak_days, locale) }) : "",
  ].filter(Boolean);
  const style = {
    "--pf-u-glow": rgba(r.g2, 0.16),
    "--pf-u-label": r.g1,
    "--pf-u-g1": rgba(r.g2, 0.42),
    "--pf-u-g2": rgba(r.g3, 0.12),
    "--pf-u-halo": r.g1,
    "--pf-u-border": rgba(r.g2, 0.3),
    "--pf-u-panel": rgba(r.g2, 0.08),
    "--pf-u-ray": rgba(r.g2, 0.07),
  } as CSSProperties;
  const delay = (ms: number) => ({ animationDelay: `${ms}ms` });
  const n = TIER_ORDER.indexOf(tier) + 1;

  return (
    <div
      className={`pf-unlock${motion ? " is-motion" : ""}`}
      style={style}
      role="dialog"
      aria-modal="true"
      aria-label={tf(t, "profile.unlock.dialog", { tier: tierName(t, tier) })}
    >
      <div className="pf-unlock__rays" aria-hidden="true" />
      <div className="pf-unlock__inner">
        <button type="button" className="pf-btn pf-btn--ghost pf-btn--icon pf-unlock__close" aria-label={t("profile.share.close")} onClick={onClose}>
          <X size={18} aria-hidden="true" />
        </button>
        <div className="pf-unlock__label pf-mono">{tf(t, "profile.unlock.label", { n })}</div>

        <div className="pf-unlock__stage" aria-hidden="true">
          <span className="pf-unlock__glow" />
          <span className="pf-unlock__halo" />
          {motion
            ? PARTICLES.map((p, i) => (
                <span key={i} className="pf-unlock__p" style={{ transform: `rotate(${p.a}deg)` }}>
                  <span
                    style={{
                      width: p.s,
                      height: p.s,
                      borderRadius: p.r,
                      background: p.c,
                      boxShadow: `0 0 10px ${p.c}`,
                      ...delay(p.d),
                    }}
                  />
                </span>
              ))
            : null}
          <span className="pf-unlock__crest">
            <RankArt tier={tier} size={232} halo emblem />
            {motion ? (
              <svg viewBox="0 0 120 120" style={{ position: "absolute", inset: 0 }}>
                <defs>
                  <linearGradient id={`${uid}s`} x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0" stopColor="#ffffff" stopOpacity="0" />
                    <stop offset="0.5" stopColor="#ffffff" stopOpacity="0.55" />
                    <stop offset="1" stopColor="#ffffff" stopOpacity="0" />
                  </linearGradient>
                  <clipPath id={`${uid}c`}>
                    <path d={RANK_SHIELD} />
                  </clipPath>
                </defs>
                <g clipPath={`url(#${uid}c)`}>
                  <rect className="pf-unlock__sweep" x="0" y="0" width="34" height="120" fill={`url(#${uid}s)`} />
                </g>
              </svg>
            ) : null}
          </span>
          {seat && seatEarned ? (
            <>
              <span className="pf-unlock__flash" />
              <span className="pf-unlock__badge">
                <BadgeArt badgeKey={seat} size={132} />
              </span>
            </>
          ) : null}
        </div>

        <h2 className={`pf-unlock__tier pf-u-rv pf-clip pf-tier-text--${tier}`} style={delay(2000)}>
          {tierName(t, tier)}
        </h2>
        {facts.length ? (
          <div className="pf-unlock__stats pf-u-rv pf-mono" style={delay(2150)}>
            {facts.join(" · ")}
          </div>
        ) : null}

        {step ? (
          <div className="pf-unlock__keep pf-u-rv" style={delay(2300)}>
            {keepsTo !== null ? (
              <div className="pf-unlock__keep-l">
                <div className="pf-unlock__keep-k pf-mono">{t("profile.unlock.you_keep")}</div>
                <div className={`pf-unlock__keep-v pf-clip pf-tier-text--${tier}`}>{bpsText(t, Math.abs(keeps - keepsTo) < 1 ? keepsTo : Math.round(keeps / 100) * 100, locale)}</div>
                {keepsFrom !== null && keepsFrom !== keepsTo ? (
                  <div className="pf-unlock__keep-s pf-mono">{tf(t, "profile.unlock.up_from", { pct: bpsText(t, keepsFrom, locale) })}</div>
                ) : null}
              </div>
            ) : null}
            {step.perks.some((p) => p !== "keep_share") ? (
              <>
                <span className="pf-unlock__rule" aria-hidden="true" />
                <div className="pf-unlock__perks">
                  {step.perks
                    .filter((p) => p !== "keep_share")
                    .map((p, i) => (
                      <div key={p} className="pf-u-rv" style={delay(2550 + i * 130)}>
                        <Perk perk={p} step={step} t={t} locale={locale} />
                      </div>
                    ))}
                </div>
              </>
            ) : null}
          </div>
        ) : null}

        <div className="pf-unlock__foot">
          {nextStep ? (
            <>
              <div
                className="pf-unlock__next"
                aria-label={tf(t, "profile.unlock.next_aria", { tier: tierName(t, nextStep.key) })}
                role="group"
              >
                <span className="pf-unlock__tease" aria-hidden="true">
                  <RankArt tier={nextStep.key} state="next" size={58} />
                </span>
                <span className="pf-u-rv" style={{ display: "flex", flexDirection: "column", gap: 3, ...delay(3200) }}>
                  <span className="pf-unlock__next-k pf-mono">
                    <Lock size={11} strokeWidth={2.4} aria-hidden="true" />
                    {t("profile.unlock.next")}
                    {" · "}
                    {nextStep.key === "zenith"
                      ? t("profile.journey.the_top")
                      : (tierDistance(t, nextStep.requirements, locale) ?? tierName(t, nextStep.key))}
                  </span>
                  <span className={`pf-unlock__next-v pf-clip pf-tier-text--${nextStep.key}`}>{tierName(t, nextStep.key)}</span>
                </span>
              </div>
              <span className="pf-unlock__vr" aria-hidden="true" />
            </>
          ) : null}
          <div className="pf-unlock__buttons pf-u-rv" style={delay(3300)}>
            <button type="button" className="pf-btn pf-btn--pri" onClick={onShare}>
              <Share2 size={15} strokeWidth={2.2} aria-hidden="true" />
              {t("profile.unlock.share")}
            </button>
            <button type="button" className="pf-btn pf-btn--sec" onClick={onClose}>
              {t("profile.unlock.see_profile")}
            </button>
            {motion ? (
              <button type="button" className="pf-btn pf-btn--ghost" onClick={onReplay}>
                <RotateCcw size={15} strokeWidth={2.2} aria-hidden="true" />
                {t("profile.unlock.replay")}
              </button>
            ) : null}
          </div>
        </div>
      </div>
    </div>
  );
}

/** One decision per handle and tier for the life of the page, so a re-render never records twice. */
const decided = new Map<string, TierKey | null>();
const noSubscription = () => () => {};

/**
 * Show the moment `tier` was reached again, as if this browser last saw `from`.
 * For the admin's sample page; the profile page must mount again to show it.
 */
export function replayTierUnlock(handle: string, from: TierKey, tier: TierKey) {
  decided.delete(`${handle}:${tier}`);
  try {
    window.localStorage.setItem(`${TIER_SEEN_KEY}${handle}`, from);
  } catch {
    // Blocked storage: the moment cannot be replayed, and nothing breaks.
  }
}

function decide(handle: string, tier: TierKey): TierKey | null {
  const key = `${handle}:${tier}`;
  if (!decided.has(key)) decided.set(key, recordTierSeen(handle, tier));
  return decided.get(key) ?? null;
}

export default function UnlockOverlay({
  profile,
  owner,
  onShare,
}: {
  profile: PublicProfile;
  owner: boolean;
  onShare: () => void;
}) {
  const reduced = useReducedMotion();
  const tier = profile.tier;
  const handle = profile.handle;
  const from = useSyncExternalStore(
    noSubscription,
    () => (owner && tier ? decide(handle, tier) : null),
    () => null,
  );
  const [dismissed, setDismissed] = useState(false);
  const [run, setRun] = useState(0);
  const open = Boolean(owner && tier && from && !dismissed);

  const close = useCallback(() => {
    if (tier) decided.set(`${handle}:${tier}`, null);
    setDismissed(true);
  }, [handle, tier]);

  useEffect(() => {
    if (!open) return;
    const prior = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = prior;
      document.removeEventListener("keydown", onKey);
    };
  }, [open, close]);

  if (!open || !tier || !from) return null;
  return (
    <UnlockStage
      key={run}
      profile={profile}
      from={from}
      tier={tier}
      motion={!reduced}
      onClose={close}
      onShare={() => {
        close();
        onShare();
      }}
      onReplay={() => setRun((n) => n + 1)}
    />
  );
}

export { UnlockOverlay };
