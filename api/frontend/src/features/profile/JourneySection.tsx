"use client";

/**
 * 02 Journey: the road from Operator to Zenith, with the badges between the
 * tiers. The road lights up to where the host is; the next badge fills like a
 * glass. Picking a stop shows what it is, what it took, and what it unlocks;
 * a tier not reached yet opens its requirements, each with where the host
 * stands and what counts toward it.
 */
import { useId, useMemo, useState, type CSSProperties, type ReactNode } from "react";
import { Check, Crown, Percent, Sparkles, Star, Users, Zap } from "lucide-react";
import { useLocale } from "@/lib/locale";
import type { Badge, PublicProfile, TierKey, TierPerk, TierStep } from "@/lib/profile-api";
import SectionLabel from "@/features/profile/SectionLabel";
import BadgeArt, { type BadgeArtState } from "@/features/profile/BadgeArt";
import RankArt from "@/features/profile/RankArt";
import {
  PERK_COLOURS,
  RANKS,
  ROAD,
  ROAD_H,
  ROAD_W,
  ROAD_Y,
  badgeVisual,
  rgba,
  roadCentres,
  roadPath,
  type RoadStop,
} from "@/features/profile/badge-catalog";
import { TIER_ORDER, formatCount, formatDay, formatPct, numberLocale } from "@/features/profile/format";
import { useInView } from "@/features/profile/motion";
import {
  badgeDesc,
  badgeLeft,
  badgeName,
  bpsText,
  pctText,
  requirementHow,
  requirementIsCount,
  requirementLeft,
  requirementNow,
  requirementText,
  requirementsSentence,
  tf,
  tierAway,
  tierDistance,
  tierName,
  unitText,
  type Translate,
} from "@/features/profile/text";

const PERK_ICON: Record<TierPerk, typeof Zap> = {
  keep_share: Percent,
  payout_weekly: Zap,
  payout_twice_weekly: Zap,
  payout_daily: Zap,
  card_art: Sparkles,
  frame: Crown,
  featured: Star,
  priority_support: Users,
};

const PAYOUT_PERKS = new Set<TierPerk>(["payout_weekly", "payout_twice_weekly", "payout_daily"]);

type StopId = `gate:${TierKey}` | `badge:${string}`;

interface Stop {
  id: StopId;
  gate: TierStep | null;
  tier: TierKey | null;
  badge: Badge | null;
  badgeKey: string | null;
  /** Reached: an earned badge, or a tier earned or held now. */
  reached: boolean;
}

function stopId(s: RoadStop): StopId {
  return "gate" in s ? `gate:${s.gate}` : `badge:${s.badge}`;
}

function badgeState(b: Badge | null): BadgeArtState {
  return b?.status === "earned" ? "earned" : b?.status === "next" ? "next" : "locked";
}

function progressOf(b: Badge | null): number {
  const p = b?.progress;
  if (!p || p.target <= 0) return 0;
  return Math.max(0, Math.min(1, p.current / p.target));
}

/** The road's stops with what the API says about each, and the one marked Next. */
export function buildRoad(profile: Pick<PublicProfile, "ladder" | "badges">) {
  const steps = profile.ladder?.steps ?? [];
  const stops: Stop[] = ROAD.map((s) => {
    if ("gate" in s) {
      const gate = steps.find((x) => x.key === s.gate) ?? null;
      return {
        id: stopId(s),
        gate,
        tier: s.gate,
        badge: null,
        badgeKey: null,
        reached: gate?.status === "earned" || gate?.status === "current",
      };
    }
    const badge = profile.badges.find((b) => b.key === s.badge) ?? null;
    return { id: stopId(s), gate: null, tier: null, badge, badgeKey: s.badge, reached: badge?.status === "earned" };
  });
  // Next: the badge in progress closest to done.
  let next = -1;
  stops.forEach((s, i) => {
    if (s.badge?.status !== "next") return;
    if (next < 0 || progressOf(s.badge) > progressOf(stops[next].badge)) next = i;
  });
  let lastReached = -1;
  stops.forEach((s, i) => {
    if (s.reached) lastReached = i;
  });
  const litTo = Math.max(next, lastReached, 0);
  return { stops, next, litTo };
}

export function Perk({ perk, step, t, locale }: { perk: TierPerk; step: TierStep; t: Translate; locale: string }) {
  let text: string;
  switch (perk) {
    case "keep_share":
      text = tf(t, "profile.perk.keep_share", { pct: bpsText(t, step.keeps_bps, locale) });
      break;
    case "card_art":
      text = step.unlocks.backdrop
        ? tf(t, "profile.perk.card_art", { art: t(`profile.backdrop.${step.unlocks.backdrop}`) })
        : "";
      break;
    case "frame":
      text = tf(t, "profile.perk.frame", { tier: tierName(t, step.unlocks.frame) });
      break;
    default:
      text = t(`profile.perk.${perk}`);
  }
  if (!text) return null;
  const Icon = PERK_ICON[perk];
  const [c1, c2] = PERK_COLOURS[perk];
  const style = { "--pf-m1": c1, "--pf-m2": c2, "--pf-msh": rgba(c2, 0.4) } as CSSProperties;
  const tip = PAYOUT_PERKS.has(perk) ? t("profile.perk.payout_tip") : null;
  return (
    <div className={`pf-perk${tip ? " pf-tipw" : ""}`} tabIndex={tip ? 0 : undefined}>
      <span className="pf-medal" style={style} aria-hidden="true">
        <Icon size={22} strokeWidth={2} />
      </span>
      <span>{text}</span>
      {tip ? (
        <span className="pf-tip pf-tip--wrap" role="tooltip">
          {tip}
        </span>
      ) : null}
    </div>
  );
}

function Perks({ head, step, t, locale }: { head: string; step: TierStep; t: Translate; locale: string }) {
  if (!step.perks.length) return null;
  return (
    <div className="pf-perks">
      <span className="pf-perks__head pf-mono">{head}</span>
      <div className="pf-perks__row">
        {step.perks.map((p) => (
          <Perk key={p} perk={p} step={step} t={t} locale={locale} />
        ))}
      </div>
    </div>
  );
}

function tierNumber(tier: TierKey): number {
  return TIER_ORDER.indexOf(tier) + 1;
}

/**
 * A tier not reached yet, opened: each requirement met or not, where the host
 * stands against it, and what counts toward it (how to get it, to the owner).
 */
function Requirements({ step, owner, t, locale }: { step: TierStep; owner: boolean; t: Translate; locale: string }) {
  const reqs = step.requirements;
  const met = reqs.filter((r) => r.met).length;
  const lang = numberLocale(locale);
  return (
    <div className={`pf-reqs pf-reqs--${step.status}`} data-testid="tier-requirements">
      <div className="pf-reqs__head">
        <h4 className="pf-reqs__title">
          {tf(t, owner ? "profile.journey.to_reach" : "profile.journey.takes", { tier: tierName(t, step.key) })}
        </h4>
        <span className="pf-reqs__count pf-mono">{tf(t, "profile.journey.reqs_met", { met, total: reqs.length })}</span>
      </div>
      <ul className="pf-reqs__list">
        {reqs.map((r, i) => {
          const name = requirementText(t, r, locale);
          const how = requirementHow(t, r, locale, owner);
          const left = requirementLeft(t, r, locale);
          const fill = requirementIsCount(r) && r.target > 0 ? Math.max(0, Math.min(1, r.current / r.target)) : null;
          return (
            <li
              key={r.key}
              className={`pf-req${r.met ? " is-met" : ""}`}
              data-req={r.key}
              style={{ "--pf-req-i": i } as CSSProperties}
            >
              <span className="pf-req__mark" aria-hidden="true">
                {r.met ? <Check size={14} strokeWidth={3} /> : null}
              </span>
              <div className="pf-req__body">
                <div className="pf-req__top">
                  <span className="pf-req__name">{name.charAt(0).toLocaleUpperCase(lang) + name.slice(1)}</span>
                  <span className="pf-req__now pf-mono">
                    {tf(t, "profile.journey.req_now", { value: requirementNow(t, r, locale) })}
                  </span>
                </div>
                {fill !== null ? (
                  <span className="pf-req__bar" aria-hidden="true">
                    <span style={{ width: `${Math.round(fill * 100)}%` }} />
                  </span>
                ) : null}
                <span className="pf-req__state pf-mono">
                  {r.met ? t("profile.journey.req_met") : (left ?? t("profile.journey.req_not_yet"))}
                </span>
                {how ? <span className="pf-req__how">{how}</span> : null}
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

export default function JourneySection({ profile, code, owner, children }: {
  profile: PublicProfile;
  code: string;
  owner: boolean;
  /** What sits under the road (the pod), inside the same section. */
  children?: ReactNode;
}) {
  const { t: rawT, displayLocale: locale } = useLocale();
  const t = rawT as Translate;
  const raw = useId();
  const uid = `pfj${raw.replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const [roadRef, seen] = useInView<HTMLDivElement>(0.25);
  const { stops, next, litTo } = useMemo(() => buildRoad(profile), [profile]);
  const steps = profile.ladder?.steps ?? [];
  const current = profile.ladder?.current ?? null;
  const defaultId: StopId | null = next >= 0 ? stops[next].id : current ? `gate:${current}` : null;
  const [picked, setPicked] = useState<StopId | null>(null);
  const selectedId = picked ?? defaultId;

  const sizes = stops.map((s, i) => (s.tier ? 80 : i === next ? 84 : 56));
  const xs = roadCentres(sizes);
  const points = xs.map((x, i) => [x, ROAD_Y[i]] as [number, number]);
  const roadAll = roadPath(points);
  const roadLit = roadPath(points, litTo);

  const gateSub = (s: Stop): string => {
    const step = s.gate;
    if (!s.tier) return "";
    if (s.tier === "zenith" && step?.status !== "earned" && step?.status !== "current") return t("profile.journey.the_top");
    const keeps = step ? tf(t, "profile.journey.keeps", { pct: bpsText(t, step.keeps_bps, locale) }) : "";
    if (step?.status === "next") return tierDistance(t, step.requirements, locale) ?? keeps;
    return keeps;
  };

  const selected = stops.find((s) => s.id === selectedId) ?? null;
  const nextStep = steps.find((s) => s.status === "next") ?? null;

  let detail: ReactNode = null;
  if (selected?.tier) {
    const step = selected.gate;
    const tier = selected.tier;
    const n = tierNumber(tier);
    const status = step?.status ?? "ahead";
    const tierN = tf(t, "profile.journey.tier_n", { n });
    let tag = tierN;
    let tagColour = RANKS[tier].g1;
    if (status === "earned" && step?.since) tag = `${tierN} · ${tf(t, "profile.journey.earned_on", { date: formatDay(step.since, locale) })}`;
    else if (status === "current" && step?.since)
      tag = `${tierN} · ${tf(t, owner ? "profile.journey.yours_since" : "profile.journey.held_since", { date: formatDay(step.since, locale) })}`;
    else if (status === "next") {
      const away = step ? tierAway(t, step.requirements, locale) : null;
      tag = away ? `${tierN} · ${away}` : tierN;
      tagColour = "var(--pf-amber)";
    } else if (status === "ahead") {
      if (tier === "zenith") {
        tag = `${tierN} · ${t("profile.journey.the_top")}`;
        tagColour = "#ff9ad5";
      } else tagColour = "var(--pf-text-4)";
    }
    // A tier not reached yet lists its requirements one by one below instead.
    const open = !!step?.requirements.length && (status === "next" || status === "ahead");
    // Operator is reached on admission; an account with no machine has it next.
    const desc =
      tier === "operator" && status === "next"
        ? t("profile.journey.admit_next")
        : tier === "operator" || !step?.requirements.length
          ? t("profile.journey.admitted")
          : open
            ? null
            : requirementsSentence(t, step.requirements, locale);
    detail = (
      <>
        <div className="pf-detail__main">
          <span className="pf-detail__art">
            <RankArt tier={tier} state={status} size={104} />
          </span>
          <div className="pf-detail__text">
            <span className="pf-detail__tag pf-mono" style={{ "--pf-detail-tag": tagColour } as CSSProperties}>
              {tag}
            </span>
            <h3 className="pf-detail__name">{tierName(t, tier)}</h3>
            {desc ? <span className="pf-detail__desc">{desc}</span> : null}
          </div>
        </div>
        {step ? (
          <Perks
            head={status === "earned" || status === "current" ? t("profile.journey.perks") : t("profile.journey.unlocks")}
            step={step}
            t={t}
            locale={locale}
          />
        ) : null}
        {open && step ? <Requirements step={step} owner={owner} t={t} locale={locale} /> : null}
      </>
    );
  } else if (selected?.badgeKey) {
    const b = selected.badge;
    const key = selected.badgeKey;
    const state = badgeState(b);
    const v = badgeVisual(key);
    const rarity = b ? t(`profile.rarity.${b.rarity}`) : "";
    let tag = rarity;
    let tagColour = "var(--pf-text-4)";
    if (state === "earned") {
      const parts = [rarity];
      if (b?.earned_at) parts.push(tf(t, "profile.journey.earned_on", { date: formatDay(b.earned_at, locale) }));
      if (b?.held_by_pct !== null && b?.held_by_pct !== undefined)
        parts.push(tf(t, "profile.journey.held_by", { pct: pctText(t, b.held_by_pct, locale, 0) }));
      tag = parts.filter(Boolean).join(" · ");
      tagColour = v?.c1 ?? tagColour;
    } else if (state === "next" && b?.progress) {
      tag = tf(t, "profile.journey.progress", {
        current: b.progress.unit === "percent" ? formatPct(b.progress.current, locale) : formatCount(b.progress.current, locale),
        target: unitText(t, b.progress.unit, b.progress.target, locale),
      });
      tagColour = "var(--pf-amber)";
    } else if (b) {
      const left = badgeLeft(t, b, locale);
      tag = left ? `${rarity} · ${tf(t, "profile.journey.to_go", { left })}` : rarity;
    }
    const p = Math.round(progressOf(b) * 100);
    detail = (
      <>
        <div className="pf-detail__main">
          <span className="pf-detail__art">
            <BadgeArt badgeKey={key} state={state} progress={progressOf(b)} size={96} />
          </span>
          <div className="pf-detail__text">
            <span className="pf-detail__tag pf-mono" style={{ "--pf-detail-tag": tagColour } as CSSProperties}>
              {tag}
            </span>
            <h3 className="pf-detail__name">{badgeName(t, key)}</h3>
            <span className="pf-detail__desc">{badgeDesc(t, { key, requirement: b?.requirement ?? null }, locale)}</span>
            {state === "next" ? (
              <span
                className="pf-bar"
                role="progressbar"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={p}
                aria-label={badgeName(t, key)}
              >
                <span className="pf-bar__fill" style={{ width: `${p}%` }} />
              </span>
            ) : null}
          </div>
        </div>
        {state === "next" && nextStep ? (
          <Perks head={tf(t, "profile.journey.next_tier", { tier: tierName(t, nextStep.key) })} step={nextStep} t={t} locale={locale} />
        ) : null}
      </>
    );
  }

  return (
    <section aria-labelledby="profile-journey">
      <SectionLabel code={code} id="profile-journey">
        {t("profile.section.journey")}
      </SectionLabel>

      <div className="pf-road-scroll" role="group" aria-label={t("profile.journey.road_label")} data-tour="road">
        <div ref={roadRef} className={`pf-road${seen ? " is-seen" : ""}`}>
          <svg
            className="pf-road__svg"
            viewBox={`0 0 ${ROAD_W} ${ROAD_H}`}
            preserveAspectRatio="none"
            aria-hidden="true"
            focusable="false"
          >
            <defs>
              <linearGradient id={`${uid}g`} x1="0" y1="0" x2="700" y2="0" gradientUnits="userSpaceOnUse">
                <stop offset="0" stopColor="#34d399" />
                <stop offset="0.35" stopColor="#38dbff" />
                <stop offset="0.7" stopColor="#9b6dff" />
                <stop offset="1" stopColor="#ffbf5e" />
              </linearGradient>
              <filter id={`${uid}b`} x="-5%" y="-60%" width="110%" height="220%">
                <feGaussianBlur stdDeviation="7" />
              </filter>
            </defs>
            <path className="pf-road__dots" d={roadAll} fill="none" strokeWidth={2.5} strokeDasharray="0.5 10" strokeLinecap="round" />
            {litTo > 0 ? (
              <>
                <path
                  className="pf-road__lit"
                  d={roadLit}
                  pathLength={1}
                  strokeDasharray="1"
                  fill="none"
                  stroke={`url(#${uid}g)`}
                  strokeWidth={14}
                  strokeOpacity={0.4}
                  filter={`url(#${uid}b)`}
                />
                <path
                  className="pf-road__lit"
                  d={roadLit}
                  pathLength={1}
                  strokeDasharray="1"
                  fill="none"
                  stroke={`url(#${uid}g)`}
                  strokeWidth={4}
                  strokeLinecap="round"
                />
              </>
            ) : null}
          </svg>

          {stops.map((s, i) => {
            const on = s.id === selectedId;
            const size = sizes[i];
            const isNext = i === next;
            const name = s.tier ? tierName(t, s.tier) : badgeName(t, s.badgeKey ?? "");
            const glowColour = s.tier ? RANKS[s.tier].g1 : (badgeVisual(s.badgeKey ?? "")?.c1 ?? "#38dbff");
            const status = s.gate?.status ?? "ahead";
            const cls = [
              "pf-node",
              s.tier === "zenith" ? "pf-node--zenith" : "",
              s.tier && status === "next" ? "pf-node--next" : "",
              s.tier && status === "ahead" && s.tier !== "zenith" ? "pf-node--locked" : "",
              isNext ? "pf-node--nextbadge" : "",
              i === 0 ? "pf-node--first" : i === stops.length - 1 ? "pf-node--last" : "",
            ]
              .filter(Boolean)
              .join(" ");
            return (
              <div
                key={s.id}
                className={cls}
                data-testid={`stop-${s.id}`}
                style={
                  {
                    left: `${((xs[i] / ROAD_W) * 100).toFixed(2)}%`,
                    top: `${ROAD_Y[i]}px`,
                    zIndex: on ? 5 : 2,
                    "--d": `${500 + i * 150}ms`,
                  } as CSSProperties
                }
              >
                <button
                  type="button"
                  className="pf-nb pf-tipw"
                  aria-pressed={on}
                  aria-label={name}
                  onClick={() => setPicked(s.id)}
                  style={{ "--pf-node-glow": rgba(glowColour, 0.5) } as CSSProperties}
                >
                  <span className="pf-nb__glow" aria-hidden="true" />
                  <span className="pf-bd">
                    {s.tier ? (
                      <RankArt tier={s.tier} state={status} size={size} />
                    ) : (
                      <BadgeArt badgeKey={s.badgeKey ?? ""} state={badgeState(s.badge)} progress={progressOf(s.badge)} size={size} />
                    )}
                  </span>
                  <span className="pf-tip" role="tooltip" aria-hidden="true">
                    {name}
                  </span>
                </button>
                {s.tier || isNext ? (
                  <div className="pf-node__label" aria-hidden="true">
                    <div className="pf-node__name">{s.tier ? tierName(t, s.tier) : t("profile.journey.next")}</div>
                    <div className="pf-node__sub pf-mono">{s.tier ? gateSub(s) : (s.badge ? badgeLeft(t, s.badge, locale) : "") ?? ""}</div>
                  </div>
                ) : null}
              </div>
            );
          })}
        </div>
      </div>

      {detail ? (
        <div key={selectedId ?? "none"} className="pf-detail pf-fa" aria-live="polite">
          {detail}
        </div>
      ) : null}

      {children}
    </section>
  );
}

export { JourneySection };
