/**
 * The share card's art as SVG markup: the page behind it, the card's
 * backdrop, the signature, the tier crest, badges and seal. The share image is
 * rendered on the server (`opengraph-image.tsx`), where CSS gradients and
 * filters are limited, so the art is drawn as SVG from the same catalog the
 * page uses. Pure functions; no data is fetched here.
 */
import type { Backdrop, Frame, TierKey } from "@/lib/profile-api";
import {
  BADGE_CATALOG,
  CROWN_PATH,
  RANKS,
  RANK_INNER,
  RANK_SHIELD,
  RAYS_D,
  SEAL_D,
  WING_PATHS,
  chevronPaths,
  type BadgeKey,
  type Contour,
} from "@/features/profile/badge-catalog";

type Rgba = [hex: string, alpha: number];

let uid = 0;
const nextId = (prefix: string) => `${prefix}${(uid = (uid + 1) % 1_000_000)}`;

/** An elliptical glow: CSS `radial-gradient(rx% ry% at x% y%, colour, transparent stop%)`. */
function glow(w: number, h: number, x: number, y: number, rx: number, ry: number, [hex, a]: Rgba, stop: number) {
  const id = nextId("g");
  const cx = (x / 100) * w;
  const cy = (y / 100) * h;
  const r = (rx / 100) * w;
  const sy = ((ry / 100) * h) / r;
  return {
    def:
      `<radialGradient id="${id}" gradientUnits="userSpaceOnUse" cx="${cx}" cy="${cy}" r="${r}" ` +
      `gradientTransform="translate(${cx} ${cy}) scale(1 ${sy.toFixed(4)}) translate(${-cx} ${-cy})">` +
      `<stop offset="0" stop-color="${hex}" stop-opacity="${a}"/><stop offset="${stop}" stop-color="${hex}" stop-opacity="0"/>` +
      `</radialGradient>`,
    use: `<rect width="${w}" height="${h}" fill="url(#${id})"/>`,
  };
}

function gridLines(w: number, h: number, step: number, colour: string, fadeTo?: number) {
  const id = nextId("p");
  const mask = nextId("m");
  const fade = nextId("f");
  const masked = fadeTo !== undefined;
  return {
    def:
      `<pattern id="${id}" width="${step}" height="${step}" patternUnits="userSpaceOnUse">` +
      `<path d="M0 0.5H${step}M0.5 0V${step}" fill="none" stroke="${colour}" stroke-width="1"/></pattern>` +
      (masked
        ? `<linearGradient id="${fade}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff"/>` +
          `<stop offset="${fadeTo}" stop-color="#fff" stop-opacity="0"/></linearGradient>` +
          `<mask id="${mask}"><rect width="${w}" height="${h}" fill="url(#${fade})"/></mask>`
        : ""),
    use: `<rect width="${w}" height="${h}" fill="url(#${id})"${masked ? ` mask="url(#${mask})"` : ""}/>`,
  };
}

function svg(w: number, h: number, defs: string, body: string): string {
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">` +
    `<defs>${defs}</defs>${body}</svg>`
  );
}

/** The image's own background: the design's three glows over a fading grid. */
export function pageBackgroundSvg(w: number, h: number): string {
  const parts = [
    glow(w, h, 6, 0, 45, 70, ["#38dbff", 0.3], 0.65),
    glow(w, h, 88, 30, 45, 80, ["#9b6dff", 0.38], 0.65),
    glow(w, h, 55, 110, 40, 50, ["#ff8f8f", 0.18], 0.7),
    gridLines(w, h, 48, "rgba(255,255,255,0.04)", 0.8),
  ];
  return svg(w, h, parts.map((p) => p.def).join(""), `<rect width="${w}" height="${h}" fill="#05080f"/>${parts.map((p) => p.use).join("")}`);
}

/** The card's backdrop, as the owner picked it. */
function backdropLayers(backdrop: Backdrop, w: number, h: number): { defs: string; body: string } {
  if (backdrop === "foil") {
    const id = nextId("l");
    const stops: [number, string][] = [
      [0, "#2a1a06"],
      [0.24, "#8a6414"],
      [0.42, "#fde68a"],
      [0.56, "#c08a24"],
      [0.72, "#ffbf5e"],
      [1, "#3a2408"],
    ];
    return {
      defs:
        `<linearGradient id="${id}" x1="0.09" y1="0.21" x2="0.91" y2="0.79">` +
        stops.map(([o, c]) => `<stop offset="${o}" stop-color="${c}"/>`).join("") +
        `</linearGradient>`,
      body: `<rect width="${w}" height="${h}" fill="url(#${id})"/>`,
    };
  }
  if (backdrop === "nebula") {
    // A conic sweep drawn as five glows around the same centre, then the vignette.
    const colours = ["#38dbff", "#9b6dff", "#ff8f8f", "#fde68a", "#34d399"];
    const blobs = colours.map((c, i) => {
      const a = (200 + i * 72) * (Math.PI / 180);
      return glow(w, h, 55 + 26 * Math.sin(a), 40 - 20 * Math.cos(a), 46, 34, [c, 0.85], 0.75);
    });
    const vignette = nextId("v");
    return {
      defs:
        blobs.map((b) => b.def).join("") +
        `<radialGradient id="${vignette}" cx="0.5" cy="0.45" r="0.6"><stop offset="0.3" stop-color="#070b14" stop-opacity="0"/>` +
        `<stop offset="1" stop-color="#070b14"/></radialGradient>`,
      body:
        `<rect width="${w}" height="${h}" fill="#1a1238"/>` +
        blobs.map((b) => b.use).join("") +
        `<rect width="${w}" height="${h}" fill="url(#${vignette})"/>`,
    };
  }
  const spec: { base: string; glows: [number, number, number, number, Rgba, number][]; grid: boolean } =
    backdrop === "aurora"
      ? {
          base: "#081018",
          grid: false,
          glows: [
            [10, 15, 70, 60, ["#34d399", 0.6], 0.65],
            [60, 5, 65, 60, ["#38dbff", 0.6], 0.65],
            [95, 55, 60, 60, ["#9b6dff", 0.65], 0.65],
          ],
        }
      : {
          base: "#0a1020",
          grid: true,
          glows: [
            [15, 8, 70, 55, ["#38dbff", 0.6], 0.7],
            [92, 30, 70, 60, ["#9b6dff", 0.7], 0.7],
            [40, 70, 60, 45, ["#ff8f8f", 0.28], 0.7],
          ],
        };
  const parts = spec.glows.map(([x, y, rx, ry, c, s]) => glow(w, h, x, y, rx, ry, c, s));
  if (spec.grid) parts.unshift(gridLines(w, h, 24, "rgba(255,255,255,0.06)"));
  return {
    defs: parts.map((p) => p.def).join(""),
    body: `<rect width="${w}" height="${h}" fill="${spec.base}"/>` + parts.map((p) => p.use).join(""),
  };
}

/**
 * The card face: backdrop, the month-by-month signature, and the fade under
 * the text. The holographic foil and glare go on top as their own layers.
 */
export function cardFaceSvg(opts: {
  backdrop: Backdrop;
  contours: Contour[];
  w: number;
  h: number;
  /** Where the signature's 300-unit square sits and how big it is. */
  sig: { top: number; size: number };
  fade: number;
}): string {
  const { w, h, sig, fade } = opts;
  const back = backdropLayers(opts.backdrop, w, h);
  const sigGrad = nextId("s");
  const fadeGrad = nextId("d");
  const foil = nextId("o");
  const glare = nextId("r");
  const scale = sig.size / 300;
  const contours = opts.contours
    .map((c) => `<path d="${c.d}" fill="none" stroke="url(#${sigGrad})" stroke-opacity="${c.opacity}" stroke-width="${c.width}"/>`)
    .join("");
  return svg(
    w,
    h,
    back.defs +
      `<linearGradient id="${sigGrad}" x1="0" y1="0" x2="300" y2="300" gradientUnits="userSpaceOnUse">` +
      `<stop offset="0" stop-color="#7ff0ff"/><stop offset="0.5" stop-color="#b69cff"/><stop offset="1" stop-color="#ffb4a0"/></linearGradient>` +
      `<linearGradient id="${fadeGrad}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#05080f" stop-opacity="0"/>` +
      `<stop offset="0.45" stop-color="#05080f" stop-opacity="0.9"/><stop offset="1" stop-color="#05080f" stop-opacity="0.9"/></linearGradient>` +
      `<linearGradient id="${foil}" x1="0" y1="0.2" x2="1" y2="0.8">` +
      `<stop offset="0.22" stop-color="#38dbff" stop-opacity="0"/><stop offset="0.36" stop-color="#38dbff" stop-opacity="0.22"/>` +
      `<stop offset="0.45" stop-color="#9b6dff" stop-opacity="0.24"/><stop offset="0.54" stop-color="#ff8f8f" stop-opacity="0.2"/>` +
      `<stop offset="0.62" stop-color="#fde68a" stop-opacity="0.2"/><stop offset="0.78" stop-color="#fde68a" stop-opacity="0"/></linearGradient>` +
      `<radialGradient id="${glare}" cx="0.28" cy="0.16" r="0.46"><stop offset="0" stop-color="#ffffff" stop-opacity="0.22"/>` +
      `<stop offset="1" stop-color="#ffffff" stop-opacity="0"/></radialGradient>`,
    back.body +
      `<g transform="translate(0 ${sig.top}) scale(${scale.toFixed(4)})">${contours}</g>` +
      `<rect y="${h - fade}" width="${w}" height="${fade}" fill="url(#${fadeGrad})"/>` +
      `<rect width="${w}" height="${h}" fill="url(#${foil})"/><rect width="${w}" height="${h}" fill="url(#${glare})"/>`,
  );
}

/** A tier's crest: the full emblem, or the compact mark beside a tier name. */
export function rankSvg(tier: TierKey, size: number, compact = false): string {
  const r = RANKS[tier];
  const e = nextId("e");
  const m = nextId("n");
  const sh = nextId("h");
  const chevrons = chevronPaths(r.chevrons);
  const defs =
    `<linearGradient id="${e}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="${r.g1}"/>` +
    `<stop offset="0.55" stop-color="${r.g2}"/><stop offset="1" stop-color="${r.g3}"/></linearGradient>` +
    `<linearGradient id="${m}" x1="0" y1="0" x2="0.7" y2="1"><stop offset="0" stop-color="#26385c"/><stop offset="1" stop-color="#0a1222"/></linearGradient>` +
    `<filter id="${sh}" x="-40%" y="-40%" width="180%" height="180%"><feDropShadow dx="0" dy="0" stdDeviation="${compact ? 4 : 7}" flood-color="${r.g1}" flood-opacity="0.55"/>` +
    `<feDropShadow dx="0" dy="${compact ? 0 : 9}" stdDeviation="${compact ? 0 : 12}" flood-color="${r.g2}" flood-opacity="${compact ? 0 : 0.45}"/></filter>`;
  const body = compact
    ? `<path d="${RANK_SHIELD}" fill="url(#${m})" stroke="url(#${e})" stroke-width="8" stroke-linejoin="round"/>` +
      `<path d="${chevrons.join(" ")}" fill="none" stroke="url(#${e})" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>`
    : (r.rays ? `<path d="${RAYS_D}" fill="none" stroke="url(#${e})" stroke-width="2.2" stroke-linecap="round"/>` : "") +
      (r.wings
        ? `<g fill="url(#${m})" stroke="url(#${e})" stroke-width="2" stroke-linejoin="round">${WING_PATHS.map((d) => `<path d="${d}"/>`).join("")}</g>`
        : "") +
      (r.crown ? `<path d="${CROWN_PATH}" fill="url(#${e})"/>` : "") +
      `<path d="${RANK_SHIELD}" fill="url(#${m})" stroke="url(#${e})" stroke-width="3" stroke-linejoin="round"/>` +
      `<path d="${RANK_INNER}" fill="none" stroke="url(#${e})" stroke-opacity="0.35" stroke-width="1.2"/>` +
      chevrons
        .map((d) => `<path d="${d}" fill="none" stroke="url(#${e})" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>`)
        .join("");
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="-12 -12 144 144">` +
    `<defs>${defs}</defs><g filter="url(#${sh})">${body}</g></svg>`
  );
}

/** An earned badge, as it sits on the card. */
export function badgeSvg(key: BadgeKey, size: number): string {
  const v = BADGE_CATALOG[key];
  const g = nextId("b");
  const c = nextId("c");
  const f = nextId("x");
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="-8 -6 116 116">` +
    `<defs><linearGradient id="${g}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="${v.c1}"/><stop offset="1" stop-color="${v.c2}"/></linearGradient>` +
    `<clipPath id="${c}"><path d="${v.shape}"/></clipPath>` +
    `<filter id="${f}" x="-30%" y="-30%" width="160%" height="160%"><feDropShadow dx="0" dy="6" stdDeviation="6" flood-color="${v.c2}" flood-opacity="0.5"/></filter></defs>` +
    `<g filter="url(#${f})"><path d="${v.shape}" fill="url(#${g})" stroke="rgba(255,255,255,0.55)" stroke-width="2.5"/></g>` +
    `<g clip-path="url(#${c})"><ellipse cx="50" cy="8" rx="64" ry="42" fill="#ffffff" opacity="0.18"/></g>` +
    `<path d="${v.shape}" fill="none" stroke="#ffffff" stroke-opacity="0.35" stroke-width="1.5" transform="translate(50 50) scale(0.8) translate(-50 -50)"/>` +
    `<g transform="translate(26 26) scale(2)" fill="none" stroke="#ffffff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${v.icon}"/></g>` +
    `</svg>`
  );
}

/** The verified seal with its check. */
export function sealSvg(size: number): string {
  const g = nextId("k");
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="-1 -1 26 26">` +
    `<defs><linearGradient id="${g}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#38dbff"/><stop offset="1" stop-color="#9b6dff"/></linearGradient></defs>` +
    `<path d="${SEAL_D}" fill="url(#${g})"/><path d="M7.6 12.3l3 3 5.8-6.2" fill="none" stroke="#ffffff" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/></svg>`
  );
}

/** The X mark in one colour, from the brand mark's own geometry. */
export function markSvg(path: string, w: number, h: number, colour: string): string {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="35.5 54 169 132"><path d="${path}" fill="${colour}"/></svg>`;
}

/** The frame's gradient as SVG, for the card's 3-unit edge. */
export function frameSvg(frame: Frame, w: number, h: number, radius: number): string {
  const id = nextId("q");
  const stops: Record<Frame, [number, string][]> = {
    operator: [[0, "#6ee7b7"], [0.5, "#38dbff"], [1, "#1b8fb0"]],
    veteran: [[0, "#7ff0ff"], [0.5, "#9b6dff"], [1, "#ff8f8f"]],
    elite: [[0, "#fff1b8"], [0.45, "#ffbf5e"], [1, "#ff8f8f"]],
    zenith: [[0, "#7ff0ff"], [0.3, "#c9a6ff"], [0.55, "#ff9ad5"], [0.8, "#fde68a"], [1, "#7ff0ff"]],
  };
  return svg(
    w,
    h,
    `<linearGradient id="${id}" x1="0" y1="0" x2="1" y2="1">${stops[frame]
      .map(([o, c]) => `<stop offset="${o}" stop-color="${c}"/>`)
      .join("")}</linearGradient>`,
    `<rect width="${w}" height="${h}" rx="${radius}" fill="url(#${id})"/>`,
  );
}

/** Server only: the share image is rendered in Node. */
export function svgDataUri(markup: string): string {
  return `data:image/svg+xml;base64,${Buffer.from(markup, "utf8").toString("base64")}`;
}

/**
 * Server only: a copy of a TrueType font with its GSUB table renamed, so the
 * share image's renderer skips it. Geist Mono's GSUB carries a chained
 * contextual lookup (type 6, format 1) that the renderer cannot parse, and it
 * threw on every share image; a monospaced face loses nothing without it.
 * The glyphs and every other table are untouched.
 */
export function withoutGsub(font: Uint8Array): Buffer {
  const out = Buffer.from(font);
  const tables = out.readUInt16BE(4);
  for (let i = 0; i < tables; i++) {
    const at = 12 + i * 16;
    if (out.toString("latin1", at, at + 4) === "GSUB") out.write("gsub", at, "latin1");
  }
  return out;
}
