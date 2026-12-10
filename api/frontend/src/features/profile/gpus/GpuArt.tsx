/**
 * The selected GPU drawn in three-quarter view. Eight common cards are drawn
 * as themselves (GpuArtCards.tsx); any other model is this three-fan card.
 * The fans turn while it works and idle slowly while it waits; an offline
 * card stands still. Illustration only: every figure beside it comes from the
 * worker. This card's shroud is dark metal; the light theme sets the
 * --pf-ga-* tokens (gpus.css) and draws it in silver with the same dark fans.
 */
import type { GpuState } from "@/lib/profile-api";
import { GpuCard, gpuArtKind } from "./GpuArtCards";

const FINS_TOP = Array.from({ length: 52 }, (_, i) => `M${140 + i * 7} 12V68`).join("");
const FINS_END = Array.from({ length: 26 }, (_, i) => `M6 ${10 + i * 6}H74`).join("");
const BLADES = [0, 40, 80, 120, 160, 200, 240, 280, 320];

/** A themed colour: the light theme's --pf-ga-* token, else the dark design's own. */
const ga = (name: string, dark: string) => `var(--pf-ga-${name}, ${dark})`;

export default function GpuArt({ uid, state, label, model = "" }: { uid: string; state: GpuState; label: string; model?: string }) {
  const fan = state === "busy" ? "pf-bigfan" : state === "idle" ? "pf-bigfan pf-bigfan--slow" : "pf-bigfan pf-bigfan--still";
  const id = (name: string) => `${uid}-${name}`;
  const url = (name: string) => `url(#${id(name)})`;
  const kind = gpuArtKind(model);
  if (kind) {
    return (
      <svg viewBox="0 30 640 340" width="100%" role="img" aria-label={label} className="pf-gpuart" data-kind={kind}>
        <GpuCard kind={kind} ctx={{ id, url, state }} />
      </svg>
    );
  }
  return (
    <svg viewBox="0 30 640 340" width="100%" role="img" aria-label={label} className="pf-gpuart" data-kind="default">
      <defs>
        <linearGradient id={id("shroud")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" style={{ stopColor: ga("shroud-a", "#2a3753") }} />
          <stop offset="0.5" style={{ stopColor: ga("shroud-b", "#151e31") }} />
          <stop offset="1" style={{ stopColor: ga("shroud-c", "#0a0f1b") }} />
        </linearGradient>
        <linearGradient id={id("spec")} x1="0" y1="0" x2="1" y2="0.35">
          <stop offset="0" stopColor="#ffffff" stopOpacity="0" />
          <stop offset="0.38" stopColor="#ffffff" stopOpacity="0" />
          <stop offset="0.46" stopColor="#ffffff" stopOpacity="0.13" />
          <stop offset="0.52" stopColor="#ffffff" stopOpacity="0" />
          <stop offset="0.8" stopColor="#ffffff" stopOpacity="0.05" />
          <stop offset="1" stopColor="#ffffff" stopOpacity="0" />
        </linearGradient>
        <linearGradient id={id("top")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" style={{ stopColor: ga("top-a", "#3a4a6c") }} />
          <stop offset="1" style={{ stopColor: ga("top-b", "#202b44") }} />
        </linearGradient>
        <linearGradient id={id("end")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" style={{ stopColor: ga("end-a", "#1c2740") }} />
          <stop offset="1" style={{ stopColor: ga("end-b", "#0a0f1a") }} />
        </linearGradient>
        <linearGradient id={id("edge")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#38dbff" />
          <stop offset="0.55" stopColor="#9b6dff" />
          <stop offset="1" stopColor="#ff8f8f" />
        </linearGradient>
        <linearGradient id={id("ring")} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#7ff0ff" />
          <stop offset="1" stopColor="#9b6dff" />
        </linearGradient>
        <linearGradient id={id("blade")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#1a2438" />
          <stop offset="1" stopColor="#34446a" />
        </linearGradient>
        <radialGradient id={id("hub")} cx="0.35" cy="0.3" r="0.8">
          <stop offset="0" stopColor="#55688f" />
          <stop offset="1" stopColor="#121a2b" />
        </radialGradient>
        <linearGradient id={id("gold")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#fde68a" />
          <stop offset="1" stopColor="#c99a35" />
        </linearGradient>
        <linearGradient id={id("brk")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#8a96ad" />
          <stop offset="1" stopColor="#4a5670" />
        </linearGradient>
        <radialGradient id={id("floor")}>
          <stop offset="0" stopColor="#38dbff" stopOpacity="0.45" />
          <stop offset="0.6" stopColor="#9b6dff" stopOpacity="0.18" />
          <stop offset="1" stopColor="#9b6dff" stopOpacity="0" />
        </radialGradient>
        <filter id={id("glow")} x="-10%" y="-400%" width="120%" height="900%">
          <feGaussianBlur stdDeviation="3" result="b" />
          <feMerge>
            <feMergeNode in="b" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
        <path id={id("bl")} d="M9 -5 C23 -17 45 -17 61 -6 C49 2 29 8 9 5 Z" />
        <g id={id("fan")}>
          <circle r="66" style={{ fill: ga("fan", "#04070d") }} stroke={url("ring")} strokeWidth="2.5" />
          <circle r="61" fill="none" stroke="#ffffff" strokeOpacity="0.06" />
          <g className={fan}>
            <circle r="62" fill="none" />
            <g fill={url("blade")} stroke="#9fc9ff" strokeOpacity="0.28" strokeWidth="0.8">
              {BLADES.map((deg) => (
                <use key={deg} href={`#${id("bl")}`} transform={deg ? `rotate(${deg})` : undefined} />
              ))}
            </g>
          </g>
          <circle r="17" fill={url("hub")} stroke="#ffffff" strokeOpacity="0.28" />
          <circle r="5.5" fill="#7ff0ff" />
        </g>
      </defs>
      <ellipse cx="330" cy="345" rx="310" ry="24" fill={url("floor")} />
      <g transform="matrix(0.55 -0.38 0 1 560 152.8)">
        <rect x="0" y="0" width="80" height="170" fill={url("end")} />
        <path d={FINS_END} style={{ stroke: ga("line", "#ffffff") }} strokeOpacity="0.09" strokeWidth="1.6" />
        <rect x="0" y="0" width="80" height="170" fill="none" style={{ stroke: ga("line", "#ffffff") }} strokeOpacity="0.14" />
      </g>
      <g transform="matrix(1 0.14 0.55 -0.38 40 80)">
        <rect x="0" y="0" width="520" height="80" fill={url("top")} />
        <path d={FINS_TOP} style={{ stroke: ga("fin", "#05080f") }} strokeOpacity="0.55" strokeWidth="2" />
        <rect x="0" y="70" width="520" height="10" style={{ fill: ga("band", "#111a2c") }} />
        <rect x="318" y="22" width="46" height="30" rx="3" fill="#080c15" stroke="#ffffff" strokeOpacity="0.2" />
        <path d="M326 30h30M326 37h30M326 44h30" stroke="#ffbf5e" strokeOpacity="0.55" strokeWidth="1.4" />
        <rect x="28" y="4" width="260" height="3.5" rx="1.5" fill={url("edge")} filter={url("glow")} />
        <rect x="0" y="0" width="520" height="80" fill="none" style={{ stroke: ga("line", "#ffffff") }} strokeOpacity="0.2" />
      </g>
      <g transform="matrix(1 0.14 0 1 40 80)">
        <rect x="8" y="166" width="504" height="7" fill="#0c2a22" />
        <rect x="62" y="170" width="250" height="13" rx="1.5" fill={url("gold")} />
        <path d="M84 170v13M106 170v13M128 170v13M150 170v13M172 170v13M216 170v13M238 170v13M260 170v13M282 170v13" stroke="#0a1120" strokeWidth="2.2" />
        <rect x="0" y="0" width="520" height="170" rx="8" fill={url("shroud")} />
        <rect x="0" y="0" width="520" height="170" rx="8" fill={url("spec")} />
        <path d="M0 26 H128 L146 10 H374 L392 26 H520 M0 146 H96 L114 160 H406 L424 146 H520" fill="none" style={{ stroke: ga("line", "#ffffff") }} strokeOpacity="0.08" strokeWidth="1.4" />
        <use href={`#${id("fan")}`} transform="translate(100 85)" />
        <use href={`#${id("fan")}`} transform="translate(260 85)" />
        <use href={`#${id("fan")}`} transform="translate(420 85)" />
        <rect x="146" y="7" width="228" height="3" rx="1.5" fill={url("edge")} filter={url("glow")} />
        <rect x="503" y="40" width="3" height="90" rx="1.5" fill={url("edge")} filter={url("glow")} />
        <g style={{ fill: ga("screw", "#4a5a7c") }}>
          <circle cx="13" cy="13" r="2.4" />
          <circle cx="507" cy="13" r="2.4" />
          <circle cx="13" cy="157" r="2.4" />
          <circle cx="507" cy="157" r="2.4" />
        </g>
        <rect x="0.6" y="0.6" width="518.8" height="168.8" rx="8" fill="none" style={{ stroke: ga("line", "#ffffff") }} strokeOpacity="0.2" strokeWidth="1.2" />
        <rect x="-13" y="-16" width="13" height="200" rx="2" fill={url("brk")} />
        <g fill="#0a0f19">
          <rect x="-10" y="18" width="7" height="22" rx="2" />
          <rect x="-10" y="48" width="7" height="22" rx="2" />
          <rect x="-10" y="78" width="7" height="22" rx="2" />
          <rect x="-10" y="108" width="7" height="22" rx="2" />
          <rect x="-10" y="138" width="7" height="22" rx="2" />
        </g>
      </g>
    </svg>
  );
}
