"use client";

import { useId, type CSSProperties } from "react";
import { badgeVisual, rgba } from "@/features/profile/badge-catalog";
import "./profile.css";

export type BadgeArtState = "earned" | "next" | "locked";

export interface BadgeArtProps {
  badgeKey: string;
  /** Earned: full colour. Next: an outline that fills with progress. Locked: a dashed outline. */
  state?: BadgeArtState;
  /** Toward the badge, 0 to 1; only drawn for `next`. */
  progress?: number;
  size?: number;
  /** Accessible name; without one the art is decorative. */
  label?: string;
  className?: string;
  /** The liquid rises when this turns true (the road lighting up). */
  fillNow?: boolean;
}

/**
 * A badge's illustration: its own silhouette and gradient, a sheen across the
 * top, a bevelled inner edge and its icon. A badge in progress fills like a
 * glass from the bottom. Reused by the road, the card, the studio, the pod and
 * the record.
 */
export default function BadgeArt({
  badgeKey,
  state = "earned",
  progress = 0,
  size = 56,
  label,
  className,
  fillNow = true,
}: BadgeArtProps) {
  const raw = useId();
  const uid = `pfb${raw.replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const v = badgeVisual(badgeKey);
  if (!v) return null;
  const pct = state === "next" ? Math.round(Math.max(0, Math.min(1, progress)) * 100) : 0;
  const ly = state === "next" ? 100 - pct : 100;
  const style = {
    "--pfb-c1": v.c1,
    "--pfb-glow": rgba(v.c2, state === "earned" ? 0.5 : 0.45),
  } as CSSProperties;

  return (
    <svg
      viewBox="0 0 100 100"
      width={size}
      height={size}
      role={label ? "img" : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
      className={["pf-badge-art", `pf-badge-art--${state}`, className].filter(Boolean).join(" ")}
      style={style}
      focusable="false"
    >
      <defs>
        <linearGradient id={`${uid}g`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor={v.c1} />
          <stop offset="1" stopColor={v.c2} />
        </linearGradient>
        <clipPath id={`${uid}c`}>
          <path d={v.shape} />
        </clipPath>
      </defs>
      <path
        className="pf-badge-art__body"
        d={v.shape}
        fill={`url(#${uid}g)`}
        fillOpacity={state === "earned" ? 1 : state === "next" ? 0.14 : 0}
        stroke={state === "earned" ? "rgba(255,255,255,0.55)" : state === "next" ? v.c1 : "rgba(255,255,255,0.3)"}
        strokeWidth={2.5}
        strokeDasharray={state === "locked" ? "5 6" : undefined}
      />
      <g clipPath={`url(#${uid}c)`}>
        {state === "next" && (
          <>
            <rect
              className={fillNow ? "pf-liq" : "pf-liq pf-liq--wait"}
              x="0"
              y={ly}
              width="100"
              height={pct}
              fill={`url(#${uid}g)`}
            />
            <rect x="0" y={ly} width="100" height="2" fill="#ffffff" opacity={pct > 0 && pct < 100 ? 0.85 : 0} />
          </>
        )}
        {state !== "locked" && <ellipse cx="50" cy="8" rx="64" ry="42" fill="#ffffff" opacity={0.18} />}
      </g>
      {state !== "locked" && (
        <path
          d={v.shape}
          fill="none"
          stroke="#ffffff"
          strokeOpacity={0.35}
          strokeWidth={1.5}
          transform="translate(50 50) scale(0.8) translate(-50 -50)"
        />
      )}
      <g
        className="pf-badge-art__icon"
        transform="translate(26 26) scale(2)"
        fill="none"
        stroke="#ffffff"
        strokeOpacity={state === "locked" ? 0.4 : 1}
        strokeWidth={1.8}
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d={v.icon} />
      </g>
    </svg>
  );
}

export { BadgeArt };
