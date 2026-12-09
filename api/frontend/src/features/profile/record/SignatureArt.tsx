"use client";

/**
 * The signature art: one closed contour per month hosted (per week on a
 * partner's card), each rippled by that period's hours. A host's rings are the
 * card's own (`signatureContours` in badge-catalog.ts); a partner's follow the
 * partner design's `sig` code, with the same two allowances for real data: the
 * ripple is scaled to the busiest period, and the rings tighten when there are
 * more periods than fit inside the card (a partner's ripple tightens with them).
 */
import { useId } from "react";
import { signatureContours } from "../badge-catalog";
import { useProfileRecord } from "./useProfileRecord";

export type SignatureVariant = "host" | "partner";

interface Shape {
  seed: number;
  base: number;
  step: number;
  maxRadius: number;
  amp0: number;
  ampK: number;
  harmonics: [number, number, number];
  weights: [number, number, number];
  shifts: [number, number, number];
  o0: number;
  last: number;
  rest: number;
  stops: [string, string, string];
}

/** The partner design's `sig` constants. */
const PARTNER: Shape = {
  seed: 3,
  base: 50,
  step: 7.2,
  maxRadius: 143.6,
  amp0: 1.5,
  ampK: 5.5,
  harmonics: [4, 6, 10],
  weights: [0.6, 0.4, 0.2],
  shifts: [0.35, -0.25, 0.6],
  o0: 0.25,
  last: 1.8,
  rest: 1,
  stops: ["#ffffff", "#d9ccff", "#fff1b8"],
};

export interface SignaturePath {
  d: string;
  opacity: number;
  width: number;
}

const STOPS: Record<SignatureVariant, [string, string, string]> = {
  host: ["#7ff0ff", "#b69cff", "#ffb4a0"],
  partner: PARTNER.stops,
};

/** One path per value, oldest innermost. A host's phase comes from `seed` (the handle), as on the card. */
export function signaturePaths(values: number[], variant: SignatureVariant = "host", seed = ""): SignaturePath[] {
  if (!values.length) return [];
  if (variant === "host") return signatureContours(values.map((hours) => ({ hours })), seed);
  const S = PARTNER;
  let sd = S.seed;
  const r2 = () => (sd = (sd * 16807) % 2147483647) / 2147483647;
  const ph = [0, 1, 2, 3].map(() => r2() * Math.PI * 2);
  const n = values.length;
  const peak = Math.max(...values) || 1;
  const step = n > 1 ? Math.min(S.step, (S.maxRadius - S.base) / (n - 1)) : 0;
  const [h1, h2, h3] = S.harmonics;
  const [w1, w2, w3] = S.weights;
  const [s1, s2, s3] = S.shifts;
  return values.map((v, k) => {
    const base = S.base + k * step;
    // Tightened rings ripple less in step, so a long record's rings never cross.
    const amp = (S.amp0 + (Math.max(0, v) / peak) * S.ampK) * (step ? step / S.step : 1);
    let d = "";
    for (let i = 0; i <= 144; i++) {
      const a = (i / 144) * Math.PI * 2;
      const r =
        base +
        amp *
          (w1 * Math.sin(h1 * a + ph[0] + k * s1) +
            w2 * Math.sin(h2 * a + ph[1] + k * s2) +
            w3 * Math.sin(h3 * a + ph[2] + k * s3));
      d += `${i ? "L" : "M"}${(150 + r * Math.cos(a)).toFixed(1)} ${(150 + r * Math.sin(a)).toFixed(1)}`;
    }
    const opacity = n > 1 ? S.o0 + (k / (n - 1)) * 0.6 : S.o0 + 0.6;
    return { d: `${d}Z`, opacity: Number(opacity.toFixed(2)), width: k === n - 1 ? S.last : S.rest };
  });
}

/** Weekly totals from the record's days, from the first week with any hours. */
export function weeklyHours(days: { hours: number; paused: boolean }[]): number[] {
  const weeks: number[] = [];
  for (let i = 0; i < days.length; i += 7) {
    weeks.push(days.slice(i, i + 7).reduce((s, d) => s + (d.paused ? 0 : Math.max(0, d.hours)), 0));
  }
  const first = weeks.findIndex((h) => h > 0);
  return first < 0 ? [] : weeks.slice(first);
}

export function SignatureArt({
  values,
  variant = "host",
  seed = "",
  size = 394,
  className,
  style,
}: {
  values: number[];
  variant?: SignatureVariant;
  /** The handle, for a host's phase. */
  seed?: string;
  size?: number;
  className?: string;
  style?: React.CSSProperties;
}) {
  const id = useId().replace(/:/g, "");
  const paths = signaturePaths(values, variant, seed);
  const [a, b, c] = STOPS[variant];
  return (
    <svg
      viewBox="0 0 300 300"
      width={size}
      height={size}
      aria-hidden="true"
      className={className}
      style={style}
      data-testid="signature-art"
    >
      <defs>
        <linearGradient id={`sig-${id}`} x1="0" y1="0" x2="300" y2="300" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor={a} />
          <stop offset="0.5" stopColor={b} />
          <stop offset="1" stopColor={c} />
        </linearGradient>
      </defs>
      {paths.map((p, i) => (
        <path
          key={i}
          d={p.d}
          fill="none"
          stroke={`url(#sig-${id})`}
          strokeOpacity={p.opacity}
          strokeWidth={p.width}
        />
      ))}
    </svg>
  );
}

/**
 * The art for a profile card, reading the record itself: a host's months, or a
 * partner's weeks. Renders nothing until the record arrives or when the
 * account has not served yet.
 */
export function RecordSignature({
  handle,
  variant = "host",
  size,
  className,
  style,
}: {
  handle: string;
  variant?: SignatureVariant;
  size?: number;
  className?: string;
  style?: React.CSSProperties;
}) {
  const { record } = useProfileRecord(handle);
  if (!record) return null;
  const values = variant === "partner" ? weeklyHours(record.days) : record.months.map((m) => m.hours);
  if (!values.length) return null;
  return <SignatureArt values={values} variant={variant} seed={handle} size={size} className={className} style={style} />;
}
