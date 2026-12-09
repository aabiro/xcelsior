"use client";

import { useId, type CSSProperties } from "react";
import type { TierKey } from "@/lib/profile-api";
import {
  CROWN_PATH,
  RANKS,
  RANK_INNER,
  RANK_SHIELD,
  RAYS_D,
  WING_PATHS,
  chevronPaths,
  rgba,
} from "@/features/profile/badge-catalog";
import "./profile.css";

export type RankArtState = "earned" | "current" | "next" | "ahead";

export interface RankArtProps {
  tier: TierKey;
  /** Earned and current glow; next is half-lit; ahead is dimmed, except Zenith, which is always shown in colour. */
  state?: RankArtState;
  size?: number;
  label?: string;
  className?: string;
  /** The dotted halo ring (the unlock moment). */
  halo?: boolean;
  /** The small mark beside the tier name: shield and chevrons only, heavier strokes. */
  compact?: boolean;
  /** The large emblem on the card: a brighter glow. */
  emblem?: boolean;
}

/**
 * A tier's crest: a shield with one to three chevrons; wings from Veteran, a
 * crown from Elite, and Zenith's turning sunburst.
 */
export default function RankArt({
  tier,
  state = "earned",
  size = 80,
  label,
  className,
  halo = false,
  compact = false,
  emblem = false,
}: RankArtProps) {
  const raw = useId();
  const uid = `pfr${raw.replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const r = RANKS[tier];
  if (!r) return null;
  const chevrons = chevronPaths(r.chevrons);
  const lit = state === "earned" || state === "current";
  const mode = emblem ? "emblem" : lit ? "lit" : r.rays ? "top" : state;
  const style = {
    "--pfr-g1": rgba(r.g1, emblem ? 0.55 : 0.5),
    "--pfr-g2": rgba(r.g2, emblem ? 0.5 : 0.35),
  } as CSSProperties;

  return (
    <svg
      viewBox="0 0 120 120"
      width={size}
      height={size}
      role={label ? "img" : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
      focusable="false"
      className={["pf-rank-art", `pf-rank-art--${mode}`, className].filter(Boolean).join(" ")}
      style={style}
    >
      <defs>
        <linearGradient id={`${uid}e`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor={r.g1} />
          <stop offset="0.55" stopColor={r.g2} />
          <stop offset="1" stopColor={r.g3} />
        </linearGradient>
        <linearGradient id={`${uid}m`} x1="0" y1="0" x2="0.7" y2="1">
          <stop offset="0" stopColor="#26385c" />
          <stop offset="1" stopColor="#0a1222" />
        </linearGradient>
      </defs>
      {compact ? (
        <>
          <path d={RANK_SHIELD} fill={`url(#${uid}m)`} stroke={`url(#${uid}e)`} strokeWidth={8} strokeLinejoin="round" />
          <path
            d={chevrons.join(" ")}
            fill="none"
            stroke={`url(#${uid}e)`}
            strokeWidth={9}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </>
      ) : (
        <>
          {halo && (
            <circle cx="60" cy="60" r="57" fill="none" stroke={`url(#${uid}e)`} strokeWidth={1.2} strokeDasharray="1.5 5" />
          )}
          {r.rays && (
            <g className="pf-rays">
              <path d={RAYS_D} fill="none" stroke={`url(#${uid}e)`} strokeWidth={2.2} strokeLinecap="round" />
            </g>
          )}
          {r.wings && (
            <g fill={`url(#${uid}m)`} stroke={`url(#${uid}e)`} strokeWidth={2} strokeLinejoin="round">
              {WING_PATHS.map((d) => (
                <path key={d} d={d} />
              ))}
            </g>
          )}
          {r.crown && <path d={CROWN_PATH} fill={`url(#${uid}e)`} />}
          <path d={RANK_SHIELD} fill={`url(#${uid}m)`} stroke={`url(#${uid}e)`} strokeWidth={3} strokeLinejoin="round" />
          <path d={RANK_INNER} fill="none" stroke={`url(#${uid}e)`} strokeOpacity={0.32} strokeWidth={1.2} />
          {chevrons.map((d) => (
            <path
              key={d}
              d={d}
              fill="none"
              stroke={`url(#${uid}e)`}
              strokeWidth={5}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          ))}
        </>
      )}
    </svg>
  );
}

export { RankArt };
