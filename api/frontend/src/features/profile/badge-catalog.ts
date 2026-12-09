/**
 * The look of every badge, rank, card art and frame on a public profile, and
 * the geometry the road and the card signature are drawn from.
 *
 * The API sends keys (`badge.key`, `tier`, `backdrop`); this file is the one
 * place a key becomes a shape, a colour and a name. Badge keys are exactly the
 * backend's (`core/badges.py`); a test fails if they drift. Plain data and pure
 * functions only, so the server-rendered share card draws from the same source.
 */
import type { Backdrop, Frame, TierKey, TierPerk } from "@/lib/profile-api";

// ── icons inside the art (lucide stroke paths on a 24 grid) ───────────────

export const ART_ICON = {
  crown: "M3 17 L2 7 L7.5 11 L12 4 L16.5 11 L22 7 L21 17 Z M5 20h14",
  sunrise: "M12 3v5M5 10.5l1.5 1.5M19 10.5 17.5 12M3 17h2M19 17h2M2 21h20M16 17a4 4 0 0 0-8 0",
  clock: "M12 7v5l3 2M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z",
  timer: "M10 2h4M12 13l3-3M12 21a8 8 0 1 0 0-16 8 8 0 0 0 0 16z",
  flame:
    "M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.07-2.14-.22-4.05 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.15.43-2.29 1-3a2.5 2.5 0 0 0 2.5 2.5z",
  power: "M12 3v9M17.7 6.8a8 8 0 1 1-11.4 0",
  check: "M5 12.5l4.5 4.5L19 7.5",
  mountain: "M3 20 9 8l4 6 3-4 5 10z",
  star: "M12 3l2.6 5.6 6.1.7-4.5 4.2 1.2 6L12 16.6 6.6 19.5l1.2-6L3.3 9.3l6.1-.7z",
  cal: "M4 5h16v16H4zM4 10h16M9 3v4M15 3v4",
} as const;

// ── badge silhouettes: each family has its own ────────────────────────────

/** A scalloped rosette: N lobes on radius `a`, bulging to `b`. */
export function scallop(N: number, a: number, b: number, c = 50): string {
  let d = "";
  for (let i = 0; i <= N; i++) {
    const t = (i / N) * 2 * Math.PI - Math.PI / 2;
    const x = c + a * Math.cos(t);
    const y = c + a * Math.sin(t);
    if (!i) d += `M${x.toFixed(2)} ${y.toFixed(2)}`;
    else {
      const m = ((i - 0.5) / N) * 2 * Math.PI - Math.PI / 2;
      d += ` Q${(c + b * Math.cos(m)).toFixed(2)} ${(c + b * Math.sin(m)).toFixed(2)} ${x.toFixed(2)} ${y.toFixed(2)}`;
    }
  }
  return `${d}Z`;
}

export const SHAPE = {
  round: "M50 4 A46 46 0 1 1 49.99 4 Z",
  hex: "M50 3 L91 26.5 V73.5 L50 97 L9 73.5 V26.5 Z",
  shield: "M50 4 L88 17 V46 C88 70 71 86 50 96 C29 86 12 70 12 46 V17 Z",
  oct: "M32 4 H68 L96 32 V68 L68 96 H32 L4 68 V32 Z",
  diamond: "M50 2 L98 50 L50 98 L2 50 Z",
  square: "M24 6 H76 A18 18 0 0 1 94 24 V76 A18 18 0 0 1 76 94 H24 A18 18 0 0 1 6 76 V24 A18 18 0 0 1 24 6 Z",
  rosette: scallop(12, 41, 53),
} as const;

/** The verified seal: a ten-lobed rosette on a 24 grid. */
export const SEAL_D = (() => {
  let d = "";
  const N = 10;
  for (let i = 0; i <= N; i++) {
    const a = (i / N) * 2 * Math.PI - Math.PI / 2;
    const x = 12 + 9.6 * Math.cos(a);
    const y = 12 + 9.6 * Math.sin(a);
    if (i === 0) d += `M${x.toFixed(2)} ${y.toFixed(2)}`;
    else {
      const am = ((i - 0.5) / N) * 2 * Math.PI - Math.PI / 2;
      d += ` Q${(12 + 13.4 * Math.cos(am)).toFixed(2)} ${(12 + 13.4 * Math.sin(am)).toFixed(2)} ${x.toFixed(2)} ${y.toFixed(2)}`;
    }
  }
  return `${d}Z`;
})();

// ── badges ────────────────────────────────────────────────────────────────

/** Exactly the backend's badge keys (`core/badges.py`). */
export const BADGE_KEYS = [
  "founding",
  "first_light",
  "century",
  "hours_1k",
  "hours_5k",
  "clean_30",
  "clean_60",
  "clean_90",
  "always_on",
  "marathon",
  "one_year",
] as const;

export type BadgeKey = (typeof BADGE_KEYS)[number];

export interface BadgeVisual {
  key: BadgeKey;
  shape: string;
  icon: string;
  /** Gradient, light to deep. */
  c1: string;
  c2: string;
  nameKey: string;
  /** Uses `{n}`, the badge's requirement, when the badge has one. */
  descKey: string;
  /** The title the badge gives the card; the name when it has no title of its own. */
  titleKey: string;
}

function badge(key: BadgeKey, shape: string, icon: string, c1: string, c2: string, hasTitle = false): BadgeVisual {
  return {
    key,
    shape,
    icon,
    c1,
    c2,
    nameKey: `profile.badge.${key}.name`,
    descKey: `profile.badge.${key}.desc`,
    titleKey: hasTitle ? `profile.badge.${key}.title` : `profile.badge.${key}.name`,
  };
}

export const BADGE_CATALOG: Record<BadgeKey, BadgeVisual> = {
  founding: badge("founding", SHAPE.rosette, ART_ICON.crown, "#fff1b8", "#d4952b", true),
  first_light: badge("first_light", SHAPE.round, ART_ICON.sunrise, "#ffe08a", "#ff8f5e"),
  century: badge("century", SHAPE.hex, ART_ICON.clock, "#a5b4ff", "#5b4bf0"),
  hours_1k: badge("hours_1k", SHAPE.hex, ART_ICON.timer, "#e2c6ff", "#8b5cf6"),
  hours_5k: badge("hours_5k", SHAPE.hex, ART_ICON.flame, "#99f6e4", "#0f766e"),
  clean_30: badge("clean_30", SHAPE.shield, ART_ICON.check, "#6ee7b7", "#0e9f96"),
  clean_60: badge("clean_60", SHAPE.shield, ART_ICON.star, "#fff1b8", "#ff9f43"),
  clean_90: badge("clean_90", SHAPE.shield, ART_ICON.star, "#fde68a", "#059669"),
  always_on: badge("always_on", SHAPE.oct, ART_ICON.power, "#8ff3ff", "#1e7bff", true),
  marathon: badge("marathon", SHAPE.diamond, ART_ICON.mountain, "#ffb0a0", "#c04bd9", true),
  one_year: badge("one_year", SHAPE.square, ART_ICON.cal, "#ffc8e8", "#e0459b"),
};

export function badgeVisual(key: string): BadgeVisual | null {
  return (BADGE_CATALOG as Record<string, BadgeVisual>)[key] ?? null;
}

export function rgba(hex: string, alpha: number): string {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
}

// ── ranks ─────────────────────────────────────────────────────────────────

export interface RankVisual {
  g1: string;
  g2: string;
  g3: string;
  chevrons: 1 | 2 | 3;
  wings: boolean;
  crown: boolean;
  /** Zenith's sunburst. */
  rays: boolean;
  /** The tier name's text gradient. */
  text: string;
}

export const RANKS: Record<TierKey, RankVisual> = {
  operator: {
    g1: "#6ee7b7", g2: "#38dbff", g3: "#1b8fb0", chevrons: 1, wings: false, crown: false, rays: false,
    text: "linear-gradient(100deg, #6ee7b7, #38dbff 60%, #7ff0ff)",
  },
  veteran: {
    g1: "#7ff0ff", g2: "#9b6dff", g3: "#6a43c9", chevrons: 2, wings: true, crown: false, rays: false,
    text: "linear-gradient(100deg, #7ff0ff, #b69cff 60%, #ffb4a0)",
  },
  elite: {
    g1: "#fde68a", g2: "#ffbf5e", g3: "#ff8f8f", chevrons: 3, wings: true, crown: true, rays: false,
    text: "linear-gradient(100deg, #fff1b8, #ffbf5e 45%, #ff8f8f)",
  },
  zenith: {
    g1: "#7ff0ff", g2: "#ff9ad5", g3: "#fde68a", chevrons: 3, wings: true, crown: true, rays: true,
    text: "linear-gradient(100deg, #7ff0ff, #c9a6ff 28%, #ff9ad5 52%, #fde68a 76%, #7ff0ff)",
  },
};

/** The chevrons stacked on a rank's shield, one to three. */
export function chevronPaths(n: 1 | 2 | 3): string[] {
  const ys = n === 1 ? [68] : n === 2 ? [62, 76] : [55, 68, 81];
  return ys.map((y) => `M45 ${y + 6} L60 ${y - 6} L75 ${y + 6}`);
}

export const WING_PATHS = [
  "M24 44 C16 38 8 30 4 21 C6 38 12 50 24 58 Z",
  "M24 64 C16 62 9 56 5 48 C7 62 13 72 24 78 Z",
  "M96 44 C104 38 112 30 116 21 C114 38 108 50 96 58 Z",
  "M96 64 C104 62 111 56 115 48 C113 62 107 72 96 78 Z",
] as const;

export const CROWN_PATH = "M44 21 L48 7 L54 16 L60 3 L66 16 L72 7 L76 21 Z";
export const RANK_SHIELD = "M60 15 L96 36 V84 L60 105 L24 84 V36 Z";
export const RANK_INNER = "M60 25 L87 41 V79 L60 95 L33 79 V41 Z";

/** Sixteen rays, alternating long and short. */
export const RAYS_D = Array.from({ length: 16 }, (_, i) => {
  const a = (i / 16) * 2 * Math.PI - Math.PI / 2;
  const r1 = 49;
  const r2 = i % 2 ? 55 : 60;
  return `M${(60 + r1 * Math.cos(a)).toFixed(1)} ${(60 + r1 * Math.sin(a)).toFixed(1)}L${(60 + r2 * Math.cos(a)).toFixed(1)} ${(60 + r2 * Math.sin(a)).toFixed(1)}`;
}).join("");

// ── card art and frames ───────────────────────────────────────────────────

const GRID_LINES =
  "linear-gradient(rgba(255,255,255,0.06) 1px, transparent 1px) 0 0 / 28px 28px, linear-gradient(90deg, rgba(255,255,255,0.06) 1px, transparent 1px) 0 0 / 28px 28px, ";

export const BACKDROPS: Record<Backdrop, { bg: string; labelKey: string }> = {
  grid: {
    labelKey: "profile.backdrop.grid",
    bg:
      GRID_LINES +
      "radial-gradient(70% 55% at 15% 8%, rgba(56,219,255,0.6), transparent 70%), radial-gradient(70% 60% at 92% 30%, rgba(155,109,255,0.7), transparent 70%), radial-gradient(60% 45% at 40% 70%, rgba(255,143,143,0.28), transparent 70%), #0a1020",
  },
  aurora: {
    labelKey: "profile.backdrop.aurora",
    bg: "radial-gradient(70% 60% at 10% 15%, rgba(52,211,153,0.6), transparent 65%), radial-gradient(65% 60% at 60% 5%, rgba(56,219,255,0.6), transparent 65%), radial-gradient(60% 60% at 95% 55%, rgba(155,109,255,0.65), transparent 65%), #081018",
  },
  foil: {
    labelKey: "profile.backdrop.foil",
    bg: "linear-gradient(125deg, #2a1a06 0%, #8a6414 24%, #fde68a 42%, #c08a24 56%, #ffbf5e 72%, #3a2408 100%)",
  },
  nebula: {
    labelKey: "profile.backdrop.nebula",
    bg: "radial-gradient(circle at 50% 45%, transparent 18%, #070b14 80%), conic-gradient(from 200deg at 55% 40%, #38dbff, #9b6dff, #ff8f8f, #fde68a, #34d399, #38dbff)",
  },
};

export const BACKDROP_KEYS = ["grid", "aurora", "foil", "nebula"] as const satisfies readonly Backdrop[];

export const FRAMES: Record<Frame, { bg: string; glow: string }> = {
  operator: { bg: "linear-gradient(140deg, #6ee7b7, #38dbff, #1b8fb0)", glow: "#38dbff" },
  veteran: { bg: "linear-gradient(140deg, #7ff0ff, #9b6dff 50%, #ff8f8f)", glow: "#9b6dff" },
  elite: { bg: "linear-gradient(140deg, #fff1b8, #ffbf5e 45%, #ff8f8f)", glow: "#ffbf5e" },
  zenith: { bg: "conic-gradient(from 0deg, #7ff0ff, #c9a6ff, #ff9ad5, #fde68a, #7ff0ff)", glow: "#ff9ad5" },
};

// ── perks ─────────────────────────────────────────────────────────────────

/** Each perk's medallion gradient. */
export const PERK_COLOURS: Record<TierPerk, [string, string]> = {
  keep_share: ["#34d399", "#0e9f96"],
  payout_weekly: ["#38dbff", "#1e7bff"],
  payout_twice_weekly: ["#38dbff", "#1e7bff"],
  payout_daily: ["#38dbff", "#1e7bff"],
  card_art: ["#ffbf5e", "#ff8f5e"],
  frame: ["#fde68a", "#d4952b"],
  featured: ["#fff1b8", "#ff9f43"],
  priority_support: ["#ffb4a0", "#ff6f91"],
};

// ── the road ──────────────────────────────────────────────────────────────

export type RoadStop = { gate: TierKey } | { badge: BadgeKey };

/** The design's sequence: where a host starts, the badges between tiers, the top. */
export const ROAD: RoadStop[] = [
  { gate: "operator" },
  { badge: "first_light" },
  { badge: "century" },
  { badge: "clean_30" },
  { badge: "hours_1k" },
  { gate: "veteran" },
  { badge: "always_on" },
  { badge: "marathon" },
  { badge: "clean_60" },
  { gate: "elite" },
  { badge: "clean_90" },
  { badge: "hours_5k" },
  { badge: "one_year" },
  { gate: "zenith" },
];

/** Each stop's height on the 244-high road. */
export const ROAD_Y = [108, 60, 42, 66, 108, 148, 166, 130, 74, 132, 166, 148, 98, 52];
export const ROAD_W = 1136;
export const ROAD_H = 244;

/** Stop centres along the road; spacing follows each stop's size so nothing touches. */
export function roadCentres(sizes: number[], width = ROAD_W): number[] {
  const span = width * 0.93;
  const inner = sizes.reduce((a, b) => a + b, 0) - sizes[0] / 2 - sizes[sizes.length - 1] / 2;
  const gap = (span - inner) / (sizes.length - 1);
  const cx: number[] = [];
  sizes.forEach((z, i) => cx.push(i ? cx[i - 1] + sizes[i - 1] / 2 + gap + z / 2 : width * 0.035));
  return cx;
}

/** A Catmull-Rom spline through the stops, as cubic segments; `upTo` limits it. */
export function roadPath(points: [number, number][], upTo = points.length - 1): string {
  const seg = (i: number) => {
    const p0 = points[Math.max(0, i - 1)];
    const p1 = points[i];
    const p2 = points[i + 1];
    const p3 = points[Math.min(points.length - 1, i + 2)];
    const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6];
    const c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
    return ` C${c1[0].toFixed(1)} ${c1[1].toFixed(1)} ${c2[0].toFixed(1)} ${c2[1].toFixed(1)} ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`;
  };
  let d = `M${points[0][0].toFixed(1)} ${points[0][1]}`;
  for (let i = 0; i < Math.min(upTo, points.length - 1); i++) d += seg(i);
  return d;
}

// ── the card signature: one contour per month hosted ──────────────────────

/** A small deterministic generator (Park-Miller), seeded from the handle. */
function seeded(text: string): () => number {
  let s = 7;
  for (let i = 0; i < text.length; i++) s = (s * 31 + text.charCodeAt(i)) % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => (s = (s * 16807) % 2147483647) / 2147483647;
}

export interface Contour {
  d: string;
  opacity: number;
  width: number;
}

/**
 * The signature on the card: one closed contour per month hosted, the oldest
 * innermost, each one's ripple shaped by that month's hours. The phase comes
 * from the handle, so every host's signature is their own and never changes
 * shape between renders.
 */
export function signatureContours(months: { hours: number }[], seedText: string): Contour[] {
  if (!months.length) return [];
  const rnd = seeded(seedText || "x");
  const ph = [0, 1, 2, 3].map(() => rnd() * Math.PI * 2);
  const most = Math.max(1, ...months.map((m) => m.hours));
  const n = months.length;
  const step = n > 1 ? Math.min(10.5, 84 / (n - 1)) : 0;
  return months.map((m, k) => {
    const base = 58 + k * step;
    const amp = 2 + (Math.max(0, m.hours) / most) * 7.5;
    let d = "";
    for (let i = 0; i <= 144; i++) {
      const a = (i / 144) * Math.PI * 2;
      const r =
        base +
        amp *
          (0.6 * Math.sin(3 * a + ph[0] + k * 0.45) +
            0.4 * Math.sin(5 * a + ph[1] - k * 0.3) +
            0.22 * Math.sin(9 * a + ph[2] + k * 0.8));
      d += `${i ? "L" : "M"}${(150 + r * Math.cos(a)).toFixed(1)} ${(150 + r * Math.sin(a)).toFixed(1)}`;
    }
    return {
      d: `${d}Z`,
      opacity: Number((0.3 + (n > 1 ? k / (n - 1) : 1) * 0.6).toFixed(2)),
      width: k === n - 1 ? 1.8 : 1.1,
    };
  });
}
