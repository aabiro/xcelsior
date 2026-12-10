/**
 * The showcase GPU drawn after the card it is: eight cards a host is most
 * likely to rack, each its own shape, finish and cooling. Consumer cards turn
 * their fans while they work; a passive data-centre card breathes its status
 * light; a module shows its die, or its coolant moving. Illustration only:
 * nothing here is a figure, and no maker's mark is drawn.
 *
 * Every card sits in the same three-quarter view as the default art
 * (GpuArt.tsx): a front face, the top edge receding up and right, the far
 * end. `faces` places a card of any length, height and thickness on the
 * same stage, so they all stand in the same spot.
 */
import type { ReactNode } from "react";
import type { GpuState } from "@/lib/profile-api";

export type GpuArtKind = "rtx2060" | "rtx3060" | "rtx4090" | "rtx5090" | "l40s" | "a100" | "h100" | "b200";

/**
 * Which drawing a model gets, from the name the worker reported. Sister cards
 * that look the same share one (a 4080 Founders card is a 4090's shape); any
 * other model keeps the default three-fan card.
 */
export function gpuArtKind(model: string): GpuArtKind | null {
  const m = ` ${model.toLowerCase().replace(/nvidia|geforce/g, " ")} `;
  if (/\bg?b[12]00\b/.test(m)) return "b200";
  if (/\bh(100|200|800)\b/.test(m)) return "h100";
  if (/\ba(100|800)\b/.test(m)) return "a100";
  if (/\bl40s?\b/.test(m)) return "l40s";
  if (/\b50[6-9]0\b/.test(m)) return "rtx5090";
  if (/\b40[89]0\b/.test(m)) return "rtx4090";
  if (/\b30[56]0\b/.test(m)) return "rtx3060";
  if (/\b20[678]0\b/.test(m)) return "rtx2060";
  return null;
}

export interface ArtCtx {
  id: (name: string) => string;
  url: (name: string) => string;
  state: GpuState;
}

const r1 = (n: number) => Math.round(n * 10) / 10;

/** The three faces of a card L long, H tall and D thick, centred where the default art stands. */
function faces(L: number, H: number, D: number) {
  const ox = r1(316 - (L + 0.55 * D - 13) / 2);
  const oy = r1(186 - (0.14 * L + H - 0.38 * D) / 2);
  return {
    front: `matrix(1 0.14 0 1 ${ox} ${oy})`,
    top: `matrix(1 0.14 0.55 -0.38 ${ox} ${oy})`,
    end: `matrix(0.55 -0.38 0 1 ${r1(ox + L)} ${r1(oy + 0.14 * L)})`,
    floor: { cx: r1(ox + (L + 0.55 * D) / 2), cy: r1(oy + 0.14 * L + H + 20), rx: r1((L + 0.55 * D) / 2 + 26) },
  };
}

/** Fans: fast while a job runs, slow while free, still otherwise (as the default art). */
function spinClass(state: GpuState): string {
  return state === "busy" ? "pf-bigfan" : state === "idle" ? "pf-bigfan pf-bigfan--slow" : "pf-bigfan pf-bigfan--still";
}

/** A status light: green and breathing while offered or working, amber while held back, dark when off. */
function Led({ x, y, w, h, state, rx = 1.2 }: { x: number; y: number; w: number; h: number; state: GpuState; rx?: number }) {
  const on = state === "busy" || state === "idle";
  const fill = state === "off" ? "#3a4252" : on ? "#34d399" : "#ffbf5e";
  const cls = state === "busy" ? "pf-galed pf-galed--busy" : state === "idle" ? "pf-galed pf-galed--idle" : "pf-galed";
  return <rect x={x} y={y} width={w} height={h} rx={rx} fill={fill} className={cls} style={{ filter: state === "off" ? undefined : `drop-shadow(0 0 3px ${fill})` }} />;
}

const BLADE = {
  swept: "M9 -5 C23 -17 45 -17 61 -6 C49 2 29 8 9 5 Z",
  thin: "M10 -3 C24 -11 44 -13 61 -5 C47 1 28 5 10 3 Z",
  wide: "M10 -9 C26 -27 52 -24 62 -3 C50 7 30 11 10 7 Z",
};

function Fan({
  cx,
  cy,
  r,
  blades,
  blade,
  ctx,
  fill,
  edge = "#9fc9ff",
  rim,
  hub,
  cap,
}: {
  cx: number;
  cy: number;
  r: number;
  blades: number;
  blade: keyof typeof BLADE;
  ctx: ArtCtx;
  fill: string;
  edge?: string;
  rim?: string;
  hub: string;
  cap: string;
}) {
  return (
    <g transform={`translate(${cx} ${cy}) scale(${r1(r / 62)})`}>
      <g className={spinClass(ctx.state)}>
        <circle r="62" fill="none" />
        <g fill={fill} stroke={edge} strokeOpacity="0.26" strokeWidth="0.8">
          {Array.from({ length: blades }, (_, i) => (
            <path key={i} d={BLADE[blade]} transform={i ? `rotate(${r1((360 * i) / blades)})` : undefined} />
          ))}
        </g>
        {rim ? <circle r="60.5" fill="none" stroke={rim} strokeWidth="2.6" /> : null}
      </g>
      <circle r="17" fill={hub} stroke="#ffffff" strokeOpacity="0.22" />
      <circle r="6" fill={cap} />
    </g>
  );
}

/** Everything every card shares: the floor's light, a glow, a sheen, the gold fingers and the bracket's metal. */
function SharedDefs({ ctx }: { ctx: ArtCtx }) {
  const { id } = ctx;
  return (
    <>
      <radialGradient id={id("floor")}>
        <stop offset="0" stopColor="#38dbff" stopOpacity="0.42" />
        <stop offset="0.6" stopColor="#9b6dff" stopOpacity="0.16" />
        <stop offset="1" stopColor="#9b6dff" stopOpacity="0" />
      </radialGradient>
      <filter id={id("glow")} x="-20%" y="-400%" width="140%" height="900%">
        <feGaussianBlur stdDeviation="2.6" result="b" />
        <feMerge>
          <feMergeNode in="b" />
          <feMergeNode in="SourceGraphic" />
        </feMerge>
      </filter>
      <linearGradient id={id("spec")} x1="0" y1="0" x2="1" y2="0.35">
        <stop offset="0" stopColor="#ffffff" stopOpacity="0" />
        <stop offset="0.36" stopColor="#ffffff" stopOpacity="0" />
        <stop offset="0.45" stopColor="#ffffff" stopOpacity="0.14" />
        <stop offset="0.52" stopColor="#ffffff" stopOpacity="0" />
        <stop offset="0.8" stopColor="#ffffff" stopOpacity="0.05" />
        <stop offset="1" stopColor="#ffffff" stopOpacity="0" />
      </linearGradient>
      <linearGradient id={id("gold")} x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stopColor="#fde68a" />
        <stop offset="1" stopColor="#c99a35" />
      </linearGradient>
      <linearGradient id={id("brk")} x1="0" y1="0" x2="1" y2="0">
        <stop offset="0" stopColor="#9aa5ba" />
        <stop offset="1" stopColor="#4a5670" />
      </linearGradient>
      <radialGradient id={id("hub")} cx="0.35" cy="0.3" r="0.8">
        <stop offset="0" stopColor="#5d6f94" />
        <stop offset="1" stopColor="#121a2b" />
      </radialGradient>
    </>
  );
}

function Floor({ f, url }: { f: ReturnType<typeof faces>; url: ArtCtx["url"] }) {
  return <ellipse cx={f.floor.cx} cy={f.floor.cy} rx={f.floor.rx} ry="22" fill={url("floor")} />;
}

/** The PCB's lip and the gold fingers under a card's front face. */
function Fingers({ L, H, url, from = 62, to = 312 }: { L: number; H: number; url: ArtCtx["url"]; from?: number; to?: number }) {
  const notches = [];
  for (let x = from + 22; x < to; x += 22) if (Math.abs(x - (from + 154)) > 6) notches.push(`M${x} ${H}v13`);
  return (
    <>
      <rect x="8" y={H - 4} width={L - 16} height="7" fill="#0c2a22" />
      <rect x={from} y={H} width={to - from} height="13" rx="1.5" fill={url("gold")} />
      <path d={notches.join("")} stroke="#0a1120" strokeWidth="2.2" />
    </>
  );
}

/** The slot bracket at the card's near end, with its vents. */
function Bracket({ H, url, dense = false }: { H: number; url: ArtCtx["url"]; dense?: boolean }) {
  const vents: ReactNode[] = [];
  if (dense) {
    for (let row = 0; row < Math.floor((H - 10) / 9); row += 1) {
      vents.push(<rect key={row} x="-10" y={8 + row * 9} width="7" height="5" rx="1.5" />);
    }
  } else {
    const n = Math.max(3, Math.floor((H - 20) / 30));
    for (let i = 0; i < n; i += 1) vents.push(<rect key={i} x="-10" y={16 + i * 30} width="7" height="22" rx="2" />);
  }
  return (
    <>
      <rect x="-13" y="-16" width="13" height={H + 30} rx="2" fill={url("brk")} />
      <g fill="#0a0f19">{vents}</g>
    </>
  );
}

/** A face's thin outline and corner screws. */
function Outline({ L, H, rx, line = "#ffffff", opacity = 0.2 }: { L: number; H: number; rx: number; line?: string; opacity?: number }) {
  return <rect x="0.6" y="0.6" width={L - 1.2} height={H - 1.2} rx={rx} fill="none" stroke={line} strokeOpacity={opacity} strokeWidth="1.2" />;
}

/** Lines across a rectangle, `step` apart: fins, grilles, brushed metal. */
function lines(x0: number, y0: number, x1: number, y1: number, step: number, vertical: boolean): string {
  const out: string[] = [];
  if (vertical) for (let x = x0; x <= x1; x += step) out.push(`M${r1(x)} ${y0}V${y1}`);
  else for (let y = y0; y <= y1; y += step) out.push(`M${x0} ${r1(y)}H${x1}`);
  return out.join("");
}

/**
 * A part raised off a board toward the viewer by `t`: its top and right sides
 * show, its face sits down and to the left. In the front face's own units.
 */
function Raised({
  x,
  y,
  w,
  h,
  t,
  face,
  top,
  side,
  rx = 1.5,
  children,
}: {
  x: number;
  y: number;
  w: number;
  h: number;
  t: number;
  face: string;
  top: string;
  side: string;
  rx?: number;
  children?: ReactNode;
}) {
  const dx = r1(-0.55 * t);
  const dy = r1(0.457 * t);
  return (
    <g>
      <path d={`M${x} ${y}H${x + w}L${r1(x + w + dx)} ${r1(y + dy)}H${r1(x + dx)}Z`} fill={top} />
      <path d={`M${x + w} ${y}V${y + h}L${r1(x + w + dx)} ${r1(y + h + dy)}V${r1(y + dy)}Z`} fill={side} />
      <g transform={`translate(${dx} ${dy})`}>
        <rect x={x} y={y} width={w} height={h} rx={rx} fill={face} />
        {children}
      </g>
    </g>
  );
}

// ── consumer cards ──────────────────────────────────────────────────────

/** RTX 2060: a short two-fan card in brushed silver, a black band through both fan wells. */
function Rtx2060({ ctx }: { ctx: ArtCtx }) {
  const L = 400;
  const H = 150;
  const D = 64;
  const f = faces(L, H, D);
  const { id, url } = ctx;
  return (
    <>
      <defs>
        <linearGradient id={id("al")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#eef1f6" />
          <stop offset="0.45" stopColor="#b9c1ce" />
          <stop offset="1" stopColor="#7a8496" />
        </linearGradient>
        <linearGradient id={id("alTop")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#d7dce5" />
          <stop offset="1" stopColor="#959eae" />
        </linearGradient>
        <linearGradient id={id("alEnd")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#8b94a5" />
          <stop offset="1" stopColor="#4c5465" />
        </linearGradient>
        <linearGradient id={id("ink")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#262c37" />
          <stop offset="0.5" stopColor="#0d1016" />
          <stop offset="1" stopColor="#1a1f28" />
        </linearGradient>
      </defs>
      <Floor f={f} url={url} />
      <g transform={f.end}>
        <rect width={D} height={H} fill={url("alEnd")} />
        <rect x="7" y="10" width={D - 14} height={H - 20} rx="2" fill="#0a0d13" />
        <path d={lines(9, 14, D - 9, H - 14, 5, false)} stroke="#7d8698" strokeOpacity="0.55" strokeWidth="1.4" />
      </g>
      <g transform={f.top}>
        <rect width={L} height={D} fill={url("alTop")} />
        <rect y="0" width={L} height="9" fill="#5f6879" opacity="0.55" />
        <rect x="40" y="3" width="176" height="3.4" rx="1.5" fill="#f4f8ff" opacity="0.9" filter={url("glow")} />
        <rect x="300" y="22" width="34" height="22" rx="2" fill="#0b0f17" stroke="#ffffff" strokeOpacity="0.25" />
        <path d="M305 28h24M305 34h24M305 40h24" stroke="#9aa3b2" strokeOpacity="0.5" strokeWidth="1.2" />
        <rect width={L} height={D} fill="none" stroke="#ffffff" strokeOpacity="0.3" />
      </g>
      <g transform={f.front}>
        <Fingers L={L} H={H} url={url} from={54} to={300} />
        <rect width={L} height={H} rx="6" fill={url("al")} />
        <path d={lines(4, 4, L - 4, H - 4, 3, false)} stroke="#ffffff" strokeOpacity="0.05" strokeWidth="1" />
        <rect y="50" width={L} height="50" fill={url("ink")} />
        <path d={`M0 50H${L}M0 100H${L}`} stroke="#ffffff" strokeOpacity="0.35" strokeWidth="1.2" />
        {[106, 294].map((cx) => (
          <g key={cx}>
            <circle cx={cx} cy="75" r="63" fill="#06080c" stroke="#d8dee8" strokeWidth="3" />
            <circle cx={cx} cy="75" r="59" fill="none" stroke="#000" strokeOpacity="0.6" strokeWidth="2" />
            <Fan cx={cx} cy={75} r={56} blades={13} blade="thin" ctx={ctx} fill="#2b3240" edge="#b9c8de" hub={url("hub")} cap="#cfd6e2" />
          </g>
        ))}
        <rect width={L} height={H} rx="6" fill={url("spec")} />
        <Outline L={L} H={H} rx={6} opacity={0.35} />
        <Bracket H={H} url={url} />
      </g>
    </>
  );
}

/** RTX 3060: a two-fan card in matte black, angled grey plates and a ring round each fan. */
function Rtx3060({ ctx }: { ctx: ArtCtx }) {
  const L = 440;
  const H = 146;
  const D = 70;
  const f = faces(L, H, D);
  const { id, url } = ctx;
  const body = `M14 0H${L - 14}L${L} 14V${H - 14}L${L - 14} ${H}H14L0 ${H - 14}V14Z`;
  return (
    <>
      <defs>
        <linearGradient id={id("sh")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#2d333e" />
          <stop offset="0.5" stopColor="#171b22" />
          <stop offset="1" stopColor="#0b0d12" />
        </linearGradient>
        <linearGradient id={id("plate")} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#555e6f" />
          <stop offset="1" stopColor="#2a303b" />
        </linearGradient>
        <linearGradient id={id("top")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#30363f" />
          <stop offset="1" stopColor="#1a1e26" />
        </linearGradient>
        <linearGradient id={id("bp")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#8b94a5" />
          <stop offset="1" stopColor="#4d5566" />
        </linearGradient>
      </defs>
      <Floor f={f} url={url} />
      <g transform={f.end}>
        <rect width={D} height={H} fill="#12151b" />
        <path d={lines(8, 8, 8, H - 8, 1, true) + lines(8, 10, D - 8, H - 10, 4.5, false)} stroke="#5b6475" strokeOpacity="0.5" strokeWidth="1.3" />
        <rect width={D} height={H} fill="none" stroke="#ffffff" strokeOpacity="0.12" />
      </g>
      <g transform={f.top}>
        <rect width={L} height={D} fill={url("top")} />
        <rect y={D - 16} width={L} height="5" fill="#0f2a1f" />
        <rect y={D - 11} width={L} height="11" fill={url("bp")} />
        <rect x="30" y="4" width="96" height="2.6" rx="1.3" fill="#7ff0ff" filter={url("glow")} />
        <rect x="356" y="18" width="34" height="22" rx="2" fill="#07090d" stroke="#ffffff" strokeOpacity="0.2" />
        <path d="M361 24h24M361 30h24M361 36h24" stroke="#ffbf5e" strokeOpacity="0.5" strokeWidth="1.2" />
        <rect width={L} height={D} fill="none" stroke="#ffffff" strokeOpacity="0.16" />
      </g>
      <g transform={f.front}>
        <Fingers L={L} H={H} url={url} from={60} to={306} />
        <path d={body} fill={url("sh")} />
        <path d={`M0 38L34 0H70L20 56V92L66 ${H}H32L0 ${H - 36}Z`} fill={url("plate")} opacity="0.9" />
        <path d={`M${L} 38L${L - 34} 0H${L - 70}L${L - 20} 56V92L${L - 66} ${H}H${L - 32}L${L} ${H - 36}Z`} fill={url("plate")} opacity="0.9" />
        <path d={`M206 0H234L228 ${H}H212Z`} fill={url("plate")} opacity="0.75" />
        <path d={`M214 18H226M214 ${H - 18}H226`} stroke="#7ff0ff" strokeWidth="2" strokeLinecap="round" filter={url("glow")} />
        {[124, 316].map((cx) => (
          <g key={cx}>
            <circle cx={cx} cy="73" r="64" fill="#06070a" stroke="#3b4250" strokeWidth="3" />
            <Fan cx={cx} cy={73} r={58} blades={11} blade="swept" ctx={ctx} fill="#1d222c" edge="#9fb4d6" rim="#454d5d" hub={url("hub")} cap="#8b94a5" />
          </g>
        ))}
        <path d={body} fill={url("spec")} />
        <path d={body} fill="none" stroke="#ffffff" strokeOpacity="0.18" strokeWidth="1.2" />
        <Bracket H={H} url={url} />
      </g>
    </>
  );
}

/** RTX 4090: a thick card in gunmetal, a pinched silver frame, one big fan and a window on the fins. */
function Rtx4090({ ctx }: { ctx: ArtCtx }) {
  const L = 520;
  const H = 160;
  const D = 104;
  const f = faces(L, H, D);
  const { id, url } = ctx;
  const win = `M272 30L506 16V${H - 16}L272 ${H - 30}Z`;
  return (
    <>
      <defs>
        <linearGradient id={id("gm")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#5c6371" />
          <stop offset="0.5" stopColor="#33373f" />
          <stop offset="1" stopColor="#1b1e24" />
        </linearGradient>
        <linearGradient id={id("gmTop")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#505764" />
          <stop offset="1" stopColor="#2a2e36" />
        </linearGradient>
        <linearGradient id={id("silver")} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#eef1f6" />
          <stop offset="0.5" stopColor="#a5adbb" />
          <stop offset="1" stopColor="#6a7385" />
        </linearGradient>
        <linearGradient id={id("winShade")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#000000" stopOpacity="0.55" />
          <stop offset="0.3" stopColor="#000000" stopOpacity="0" />
          <stop offset="1" stopColor="#000000" stopOpacity="0.35" />
        </linearGradient>
        <clipPath id={id("win")}>
          <path d={win} />
        </clipPath>
      </defs>
      <Floor f={f} url={url} />
      <g transform={f.end}>
        <rect width={D} height={H} fill="#0a0c10" />
        <path d={lines(6, 8, D - 6, H - 8, 4, false)} stroke="#6b7486" strokeOpacity="0.6" strokeWidth="1.4" />
        <rect x="1.5" y="1.5" width={D - 3} height={H - 3} fill="none" stroke={url("silver")} strokeWidth="3" />
      </g>
      <g transform={f.top}>
        <rect width={L} height={D} fill={url("gmTop")} />
        <path d={`M0 2H${L}M0 ${D - 2}H${L}`} stroke={url("silver")} strokeWidth="4" />
        <rect x="36" y="7" width="210" height="3.4" rx="1.5" fill="#ffffff" opacity="0.92" filter={url("glow")} />
        <rect x="300" y="36" width="36" height="24" rx="3" fill="#0b0d12" stroke="#ffffff" strokeOpacity="0.2" />
        <path d="M306 43h24M306 50h24" stroke="#9aa3b2" strokeOpacity="0.55" strokeWidth="1.3" />
        <rect width={L} height={D} fill="none" stroke="#ffffff" strokeOpacity="0.18" />
      </g>
      <g transform={f.front}>
        <Fingers L={L} H={H} url={url} />
        <rect width={L} height={H} rx="10" fill={url("gm")} />
        <path d={win} fill="#07090c" />
        <g clipPath={url("win")}>
          <path d={lines(274, 10, 506, H - 10, 5, true)} stroke="#5d6573" strokeOpacity="0.8" strokeWidth="1.7" />
          <path d={win} fill={url("winShade")} />
        </g>
        <circle cx="134" cy="80" r="72" fill="#050608" />
        <Fan cx={134} cy={80} r={68} blades={7} blade="wide" ctx={ctx} fill="#20252e" edge="#c3cfe3" rim="#4c5566" hub={url("hub")} cap="#d5dbe5" />
        <path d={`M0 6L262 28L${L} 6M0 ${H - 6}L262 ${H - 28}L${L} ${H - 6}M262 28V${H - 28}`} fill="none" stroke="#0c0e12" strokeWidth="11" strokeLinejoin="round" strokeOpacity="0.6" />
        <path d={`M0 6L262 28L${L} 6M0 ${H - 6}L262 ${H - 28}L${L} ${H - 6}M262 28V${H - 28}`} fill="none" stroke={url("silver")} strokeWidth="8" strokeLinejoin="round" />
        <path d={`M0 4L262 26L${L} 4M0 ${H - 8}L262 ${H - 30}L${L} ${H - 8}`} fill="none" stroke="#ffffff" strokeOpacity="0.55" strokeWidth="1.2" strokeLinejoin="round" />
        <circle cx="134" cy="80" r="72" fill="none" stroke={url("silver")} strokeWidth="4" />
        <rect width={L} height={H} rx="10" fill={url("spec")} />
        <rect x="2" y="2" width={L - 4} height={H - 4} rx="9" fill="none" stroke={url("silver")} strokeWidth="4" />
        <Bracket H={H} url={url} />
      </g>
    </>
  );
}

/** RTX 5090: a slim black card, a fan at each end over open fins, a white light in the middle. */
function Rtx5090({ ctx }: { ctx: ArtCtx }) {
  const L = 500;
  const H = 150;
  const D = 70;
  const f = faces(L, H, D);
  const { id, url } = ctx;
  const ends = [98, 402];
  return (
    <>
      <defs>
        <linearGradient id={id("blk")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#262a33" />
          <stop offset="0.5" stopColor="#121419" />
          <stop offset="1" stopColor="#08090c" />
        </linearGradient>
        <linearGradient id={id("blkTop")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#2b3038" />
          <stop offset="1" stopColor="#15181d" />
        </linearGradient>
        <linearGradient id={id("frame")} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#b9c1ce" />
          <stop offset="1" stopColor="#4a5160" />
        </linearGradient>
        {ends.map((cx) => (
          <clipPath key={cx} id={id(`well${cx}`)}>
            <circle cx={cx} cy="75" r="62" />
          </clipPath>
        ))}
      </defs>
      <Floor f={f} url={url} />
      <g transform={f.end}>
        <rect width={D} height={H} fill="#0b0c10" />
        <path d={lines(6, 8, D - 6, H - 8, 4, false)} stroke="#5f6878" strokeOpacity="0.55" strokeWidth="1.3" />
        <rect x="1" y="1" width={D - 2} height={H - 2} fill="none" stroke={url("frame")} strokeWidth="2" />
      </g>
      <g transform={f.top}>
        <rect width={L} height={D} fill={url("blkTop")} />
        <path d={`M0 1.5H${L}M0 ${D - 1.5}H${L}`} stroke={url("frame")} strokeWidth="3" />
        <rect x="160" y="6" width="180" height="3.2" rx="1.5" fill="#ffffff" opacity="0.9" filter={url("glow")} />
        <rect x="362" y="26" width="34" height="22" rx="3" fill="#060709" stroke="#ffffff" strokeOpacity="0.2" />
        <rect width={L} height={D} fill="none" stroke="#ffffff" strokeOpacity="0.14" />
      </g>
      <g transform={f.front}>
        <Fingers L={L} H={H} url={url} from={70} to={316} />
        <rect width={L} height={H} rx="9" fill={url("blk")} />
        {ends.map((cx) => (
          <g key={cx}>
            <circle cx={cx} cy="75" r="62" fill="#040506" />
            <g clipPath={url(`well${cx}`)}>
              <path d={lines(cx - 62, 10, cx + 62, 140, 5, true)} stroke="#3d4452" strokeOpacity="0.75" strokeWidth="1.5" />
            </g>
            <Fan cx={cx} cy={75} r={58} blades={7} blade="wide" ctx={ctx} fill="#1a1f29" edge="#c3cfe3" rim="#55606f" hub={url("hub")} cap="#c5ccd8" />
            <circle cx={cx} cy="75" r="62" fill="none" stroke={url("frame")} strokeWidth="2.5" />
          </g>
        ))}
        <rect x="174" y="24" width="152" height="102" rx="7" fill="#0d0f13" stroke="#ffffff" strokeOpacity="0.08" />
        <path d={lines(182, 30, 318, 120, 6, true)} stroke="#2a2f38" strokeOpacity="0.9" strokeWidth="1.4" />
        <rect x="188" y="73.5" width="124" height="3" rx="1.5" fill="#eef3ff" opacity="0.9" filter={url("glow")} />
        <rect width={L} height={H} rx="9" fill={url("spec")} />
        <rect x="3" y="3" width={L - 6} height={H - 6} rx="7" fill="none" stroke={url("frame")} strokeWidth="2" />
        <Bracket H={H} url={url} />
      </g>
    </>
  );
}

// ── data-centre cards: passive, cooled by the server's own fans ──────────

/** L40S: a passive graphite card, a perforated face over its fins, silver rails top and bottom. */
function L40s({ ctx }: { ctx: ArtCtx }) {
  const L = 520;
  const H = 168;
  const D = 76;
  const f = faces(L, H, D);
  const { id, url } = ctx;
  return (
    <>
      <defs>
        <linearGradient id={id("gr")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#353a44" />
          <stop offset="0.5" stopColor="#1c1f25" />
          <stop offset="1" stopColor="#0e1014" />
        </linearGradient>
        <linearGradient id={id("grTop")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#3a404b" />
          <stop offset="1" stopColor="#20242b" />
        </linearGradient>
        <linearGradient id={id("rail")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#dde2ea" />
          <stop offset="1" stopColor="#7d8698" />
        </linearGradient>
        <pattern id={id("perf")} width="10" height="17.32" patternUnits="userSpaceOnUse">
          <rect width="10" height="17.32" fill="#101318" />
          <circle cx="5" cy="4.33" r="3.1" fill="#4a5262" />
          <circle cx="0" cy="12.99" r="3.1" fill="#4a5262" />
          <circle cx="10" cy="12.99" r="3.1" fill="#4a5262" />
        </pattern>
        <linearGradient id={id("perfShade")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#000000" stopOpacity="0.45" />
          <stop offset="0.4" stopColor="#000000" stopOpacity="0" />
          <stop offset="1" stopColor="#000000" stopOpacity="0.4" />
        </linearGradient>
      </defs>
      <Floor f={f} url={url} />
      <g transform={f.end}>
        <rect width={D} height={H} fill="#090b0e" />
        <path d={lines(5, 6, D - 5, H - 34, 3.4, false)} stroke="#8a93a5" strokeOpacity="0.7" strokeWidth="1.2" />
        <rect x="20" y={H - 28} width="30" height="20" rx="2" fill="#040506" stroke="#ffffff" strokeOpacity="0.22" />
        <path d={`M24 ${H - 22}h22M24 ${H - 15}h22`} stroke="#ffbf5e" strokeOpacity="0.5" strokeWidth="1.1" />
        <rect width={D} height={H} fill="none" stroke={url("rail")} strokeOpacity="0.6" strokeWidth="2" />
      </g>
      <g transform={f.top}>
        <rect width={L} height={D} fill={url("grTop")} />
        <path d={`M0 2H${L}M0 ${D - 2}H${L}`} stroke={url("rail")} strokeWidth="4" />
        <path d={lines(40, 14, 480, D - 14, 6, true)} stroke="#0c0e12" strokeOpacity="0.55" strokeWidth="2" />
        <Led x={474} y={6} w={26} h={3} state={ctx.state} />
        <rect width={L} height={D} fill="none" stroke="#ffffff" strokeOpacity="0.16" />
      </g>
      <g transform={f.front}>
        <Fingers L={L} H={H} url={url} from={52} to={350} />
        <rect width={L} height={H} rx="4" fill={url("gr")} />
        <rect width={L} height="12" fill={url("rail")} />
        <rect y={H - 12} width={L} height="12" fill={url("rail")} />
        <rect x="24" y="24" width={L - 48} height={H - 48} rx="5" fill={url("perf")} />
        <rect x="24" y="24" width={L - 48} height={H - 48} rx="5" fill={url("perfShade")} />
        <rect x="24" y="24" width={L - 48} height={H - 48} rx="5" fill="none" stroke="#000" strokeOpacity="0.7" strokeWidth="2" />
        <rect x="25.5" y="25.5" width={L - 51} height={H - 51} rx="4" fill="none" stroke="#ffffff" strokeOpacity="0.12" />
        <rect x="200" y={H - 9} width="120" height="4" rx="2" fill="#0f1217" opacity="0.6" />
        <Led x={8} y={H - 30} w={5} h={12} state={ctx.state} />
        <rect width={L} height={H} rx="4" fill={url("spec")} />
        <Outline L={L} H={H} rx={4} opacity={0.22} />
        <Bracket H={H} url={url} dense />
      </g>
    </>
  );
}

/** A100: a passive card in brushed gold, faceted, with a black window on its fins. */
function A100({ ctx }: { ctx: ArtCtx }) {
  const L = 520;
  const H = 168;
  const D = 76;
  const f = faces(L, H, D);
  const { id, url } = ctx;
  const facets: string[] = [];
  for (let x = -H; x < 330; x += 42) {
    facets.push(`M${x} ${H}L${x + H} 0`);
    facets.push(`M${x + H} ${H}L${x} 0`);
  }
  return (
    <>
      <defs>
        <linearGradient id={id("au")} x1="0" y1="0" x2="0.4" y2="1">
          <stop offset="0" stopColor="#fbe3a2" />
          <stop offset="0.45" stopColor="#d6ad58" />
          <stop offset="1" stopColor="#8d6922" />
        </linearGradient>
        <linearGradient id={id("auTop")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#ecca7c" />
          <stop offset="1" stopColor="#ad853a" />
        </linearGradient>
        <linearGradient id={id("auEnd")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#a07a32" />
          <stop offset="1" stopColor="#5a4214" />
        </linearGradient>
        <clipPath id={id("facets")}>
          <rect x="8" y="8" width="312" height={H - 16} rx="3" />
        </clipPath>
      </defs>
      <Floor f={f} url={url} />
      <g transform={f.end}>
        <rect width={D} height={H} fill={url("auEnd")} />
        <rect x="6" y="8" width={D - 12} height={H - 16} rx="2" fill="#0b0b0c" />
        <path d={lines(8, 12, D - 8, H - 12, 3.6, false)} stroke="#9b8758" strokeOpacity="0.6" strokeWidth="1.2" />
      </g>
      <g transform={f.top}>
        <rect width={L} height={D} fill={url("auTop")} />
        <path d={`M0 3H${L}M0 ${D - 3}H${L}`} stroke="#6b4f16" strokeOpacity="0.55" strokeWidth="2" />
        <Led x={474} y={7} w={26} h={3} state={ctx.state} />
        <rect width={L} height={D} fill="none" stroke="#fff3c4" strokeOpacity="0.35" />
      </g>
      <g transform={f.front}>
        <Fingers L={L} H={H} url={url} from={52} to={350} />
        <rect width={L} height={H} rx="4" fill={url("au")} />
        <g clipPath={url("facets")}>
          <path d={facets.join("")} stroke="#fff6d2" strokeOpacity="0.4" strokeWidth="1.3" />
          <path d={facets.join("")} stroke="#5c4310" strokeOpacity="0.32" strokeWidth="1.3" transform="translate(1.6 1.2)" />
        </g>
        <rect x="8" y="8" width="312" height={H - 16} rx="3" fill="none" stroke="#5c4310" strokeOpacity="0.4" />
        <rect x="334" y="16" width={L - 350} height={H - 32} rx="4" fill="#09090a" />
        <path d={lines(338, 20, L - 20, H - 20, 4.6, true)} stroke="#4c4f57" strokeOpacity="0.85" strokeWidth="1.6" />
        <rect x="334" y="16" width={L - 350} height={H - 32} rx="4" fill="none" stroke="#fff3c4" strokeOpacity="0.4" strokeWidth="1.4" />
        <Led x={8} y={H - 30} w={5} h={12} state={ctx.state} />
        <rect width={L} height={H} rx="4" fill={url("spec")} />
        <Outline L={L} H={H} rx={4} line="#fff3c4" opacity={0.45} />
        <Bracket H={H} url={url} dense />
      </g>
    </>
  );
}

// ── modules: the board itself, no shroud ────────────────────────────────

/** Tiny parts in rows: capacitors round a package. */
function caps(x0: number, y: number, n: number, step: number): ReactNode[] {
  return Array.from({ length: n }, (_, i) => <rect key={`${x0}-${y}-${i}`} x={x0 + i * step} y={y} width="5" height="3" rx="0.6" fill="#c9a36b" />);
}

/** Mounting holes: plated rings. */
function Holes({ at }: { at: [number, number][] }) {
  return (
    <>
      {at.map(([x, y]) => (
        <g key={`${x}-${y}`}>
          <circle cx={x} cy={y} r="7.5" fill="#d8b25c" />
          <circle cx={x} cy={y} r="4.5" fill="#030504" />
        </g>
      ))}
    </>
  );
}

/** Board traces: faint copper runs, the same every time. */
function traces(L: number, H: number): string {
  const out: string[] = [];
  for (let i = 0; i < 14; i += 1) {
    const y = 30 + ((i * 37) % (H - 60));
    const x = 20 + ((i * 53) % 60);
    const bend = 90 + ((i * 29) % 80);
    out.push(`M${x} ${y}H${x + bend}l12 12H${L - 30 - ((i * 17) % 50)}`);
  }
  return out.join("");
}

/** H100: the SXM module, a green board with the die and six memory stacks on their package. */
function H100({ ctx }: { ctx: ArtCtx }) {
  const L = 430;
  const H = 220;
  const D = 10;
  const f = faces(L, H, D);
  const { id, url } = ctx;
  const working = ctx.state === "busy" || ctx.state === "idle";
  const hbm = [60, 99, 138];
  return (
    <>
      <defs>
        <linearGradient id={id("pcb")} x1="0" y1="0" x2="0.3" y2="1">
          <stop offset="0" stopColor="#164a36" />
          <stop offset="0.5" stopColor="#0c2d21" />
          <stop offset="1" stopColor="#061911" />
        </linearGradient>
        <linearGradient id={id("die")} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#2a3142" />
          <stop offset="0.5" stopColor="#0b0e15" />
          <stop offset="1" stopColor="#1a2030" />
        </linearGradient>
        <linearGradient id={id("hbm")} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#d6dce6" />
          <stop offset="1" stopColor="#7e8797" />
        </linearGradient>
        <linearGradient id={id("sheen")} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#7ff0ff" stopOpacity="0" />
          <stop offset="0.5" stopColor="#7ff0ff" stopOpacity="0.5" />
          <stop offset="1" stopColor="#9b6dff" stopOpacity="0" />
        </linearGradient>
      </defs>
      <Floor f={f} url={url} />
      <g transform={f.end}>
        <rect width={D} height={H} fill="#082018" />
        <path d={`M${D / 2} 0V${H}`} stroke="#d8b25c" strokeOpacity="0.5" strokeWidth="1" />
      </g>
      <g transform={f.top}>
        <rect width={L} height={D} fill="#0d3324" />
        <path d={`M0 ${D / 2}H${L}`} stroke="#d8b25c" strokeOpacity="0.5" strokeWidth="1" />
      </g>
      <g transform={f.front}>
        <rect width={L} height={H} rx="8" fill={url("pcb")} />
        <path d={traces(L, H)} fill="none" stroke="#e7b06e" strokeOpacity="0.13" strokeWidth="1.2" />
        <Holes at={[[18, 18], [L - 18, 18], [18, H - 18], [L - 18, H - 18], [L / 2, 14], [L / 2, H - 14]]} />
        {[0, 1, 2, 3, 4].map((i) => (
          <g key={i}>
            <Raised x={34} y={40 + i * 30} w={18} h={18} t={6} face="#1d2027" top="#3a3f49" side="#0b0d10" />
            <Raised x={58} y={40 + i * 30} w={18} h={18} t={6} face="#1d2027" top="#3a3f49" side="#0b0d10" />
            <Raised x={L - 76} y={40 + i * 30} w={18} h={18} t={6} face="#1d2027" top="#3a3f49" side="#0b0d10" />
            <Raised x={L - 52} y={40 + i * 30} w={18} h={18} t={6} face="#1d2027" top="#3a3f49" side="#0b0d10" />
          </g>
        ))}
        {caps(118, 38, 20, 10)}
        {caps(118, 186, 20, 10)}
        <Raised x={104} y={46} w={222} h={134} t={3} face="#2c3a33" top="#4a5a51" side="#18211c" rx={4}>
          <rect x="104" y="46" width="222" height="134" rx="4" fill="none" stroke="#ffffff" strokeOpacity="0.1" />
        </Raised>
        {hbm.map((y) => (
          <g key={y}>
            <Raised x={118} y={y} w={40} h={34} t={7} face={url("hbm")} top="#eef1f6" side="#5d6676" rx={1} />
            <Raised x={272} y={y} w={40} h={34} t={7} face={url("hbm")} top="#eef1f6" side="#5d6676" rx={1} />
          </g>
        ))}
        <Raised x={166} y={56} w={100} h={116} t={6} face={url("die")} top="#3b4357" side="#05070b" rx={2}>
          <rect x="166" y="56" width="100" height="116" rx="2" fill={url("sheen")} className={working ? `pf-gasheen${ctx.state === "busy" ? " pf-gasheen--busy" : ""}` : undefined} opacity={working ? 0.35 : 0.12} />
          <rect x="166" y="56" width="100" height="116" rx="2" fill="none" stroke="#ffffff" strokeOpacity="0.16" />
        </Raised>
        <Raised x={64} y={H - 26} w={120} h={14} t={5} face="#121418" top="#2e333c" side="#050607" rx={2}>
          <path d={lines(70, H - 22, 178, H - 16, 4, true)} stroke="#d8b25c" strokeOpacity="0.6" strokeWidth="1" />
        </Raised>
        <Raised x={L - 184} y={H - 26} w={120} h={14} t={5} face="#121418" top="#2e333c" side="#050607" rx={2}>
          <path d={lines(L - 178, H - 22, L - 70, H - 16, 4, true)} stroke="#d8b25c" strokeOpacity="0.6" strokeWidth="1" />
        </Raised>
        <Led x={L - 28} y={34} w={6} h={4} state={ctx.state} />
        <rect width={L} height={H} rx="8" fill={url("spec")} opacity="0.6" />
        <Outline L={L} H={H} rx={8} line="#9fe3c1" opacity={0.22} />
      </g>
    </>
  );
}

/** B200: a dark board under a copper cold plate over its two dies, coolant running in and out. */
function B200({ ctx }: { ctx: ArtCtx }) {
  const L = 450;
  const H = 224;
  const D = 10;
  const f = faces(L, H, D);
  const { id, url } = ctx;
  const flow = ctx.state === "busy" ? "pf-gaflow" : ctx.state === "idle" ? "pf-gaflow pf-gaflow--slow" : undefined;
  const plate = { x: 100, y: 48, w: 250, h: 128, t: 16 };
  const fx = r1(-0.55 * plate.t);
  const fy = r1(0.457 * plate.t);
  const hoses = [
    { x: 170, c: ["#7cc4ff", "#2f6fd6", "#163c8a"], d: "M170 48 C168 12 192 -14 232 -34 S292 -60 318 -78" },
    { x: 282, c: ["#ffc27a", "#e0702e", "#8f3a12"], d: "M282 48 C284 10 314 -12 350 -26 S404 -48 432 -66" },
  ];
  const serp = (x0: number) => {
    let d = `M${x0 + 8} ${plate.y + 22}`;
    for (let i = 0; i < 6; i += 1) d += i % 2 ? `H${x0 + 8}v14` : `H${x0 + 92}v14`;
    return d;
  };
  return (
    <>
      <defs>
        <linearGradient id={id("pcb")} x1="0" y1="0" x2="0.3" y2="1">
          <stop offset="0" stopColor="#1b2230" />
          <stop offset="0.5" stopColor="#0d121b" />
          <stop offset="1" stopColor="#06080d" />
        </linearGradient>
        <linearGradient id={id("cu")} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#ffc89a" />
          <stop offset="0.45" stopColor="#d27f45" />
          <stop offset="1" stopColor="#7c3d19" />
        </linearGradient>
        <linearGradient id={id("cuTop")} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#ffd9b8" />
          <stop offset="1" stopColor="#c3743f" />
        </linearGradient>
        <linearGradient id={id("steel")} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#eef1f6" />
          <stop offset="1" stopColor="#7d8698" />
        </linearGradient>
        <linearGradient id={id("hoseFade")} gradientUnits="userSpaceOnUse" x1="0" y1="-52" x2="0" y2="0">
          <stop offset="0" stopColor="#ffffff" stopOpacity="0" />
          <stop offset="1" stopColor="#ffffff" stopOpacity="1" />
        </linearGradient>
        <mask id={id("hoses")} maskUnits="userSpaceOnUse" x="0" y="-140" width={L} height="220">
          <rect x="0" y="-140" width={L} height="220" fill={url("hoseFade")} />
        </mask>
        {hoses.map((h) => (
          <linearGradient key={h.x} id={id(`hose${h.x}`)} x1="0" y1="0" x2="1" y2="0">
            <stop offset="0" stopColor={h.c[2]} />
            <stop offset="0.45" stopColor={h.c[1]} />
            <stop offset="0.6" stopColor={h.c[0]} />
            <stop offset="1" stopColor={h.c[2]} />
          </linearGradient>
        ))}
      </defs>
      <Floor f={f} url={url} />
      <g transform={f.end}>
        <rect width={D} height={H} fill="#070a10" />
        <path d={`M${D / 2} 0V${H}`} stroke="#d8b25c" strokeOpacity="0.45" strokeWidth="1" />
      </g>
      <g transform={f.top}>
        <rect width={L} height={D} fill="#121826" />
        <path d={`M0 ${D / 2}H${L}`} stroke="#d8b25c" strokeOpacity="0.45" strokeWidth="1" />
      </g>
      <g transform={f.front}>
        <rect width={L} height={H} rx="8" fill={url("pcb")} />
        <path d={traces(L, H)} fill="none" stroke="#e7b06e" strokeOpacity="0.1" strokeWidth="1.2" />
        <Holes at={[[18, 18], [L - 18, 18], [18, H - 18], [L - 18, H - 18], [L / 2, H - 14]]} />
        {[0, 1, 2, 3, 4].map((i) => (
          <g key={i}>
            <Raised x={30} y={44 + i * 30} w={18} h={18} t={6} face="#1d2027" top="#3a3f49" side="#0b0d10" />
            <Raised x={54} y={44 + i * 30} w={18} h={18} t={6} face="#1d2027" top="#3a3f49" side="#0b0d10" />
            <Raised x={L - 72} y={44 + i * 30} w={18} h={18} t={6} face="#1d2027" top="#3a3f49" side="#0b0d10" />
            <Raised x={L - 48} y={44 + i * 30} w={18} h={18} t={6} face="#1d2027" top="#3a3f49" side="#0b0d10" />
          </g>
        ))}
        {caps(104, 186, 24, 10)}
        <Raised x={plate.x} y={plate.y} w={plate.w} h={plate.h} t={plate.t} face={url("cu")} top={url("cuTop")} side="#6a3314" rx={6}>
          {[plate.x + 18, plate.x + 132].map((x0) => (
            <g key={x0}>
              <rect x={x0} y={plate.y + 14} width="100" height={plate.h - 28} rx="5" fill="#000" fillOpacity="0.12" stroke="#5a2a10" strokeOpacity="0.55" />
              <path d={serp(x0)} fill="none" stroke="#ffe2c6" strokeOpacity="0.35" strokeWidth="1.6" />
            </g>
          ))}
          {[
            [plate.x + 9, plate.y + 9],
            [plate.x + plate.w - 9, plate.y + 9],
            [plate.x + 9, plate.y + plate.h - 9],
            [plate.x + plate.w - 9, plate.y + plate.h - 9],
            [plate.x + plate.w / 2, plate.y + 9],
            [plate.x + plate.w / 2, plate.y + plate.h - 9],
          ].map(([x, y]) => (
            <circle key={`${x}-${y}`} cx={x} cy={y} r="3.2" fill={url("steel")} stroke="#3a1a08" strokeOpacity="0.6" />
          ))}
        </Raised>
        <g transform={`translate(${fx} ${fy})`}>
          {hoses.map((h) => (
            <g key={h.x}>
              <g mask={url("hoses")}>
                <path d={h.d} fill="none" stroke="#05070b" strokeOpacity="0.5" strokeWidth="18" strokeLinecap="round" />
                <path d={h.d} fill="none" stroke={url(`hose${h.x}`)} strokeWidth="14" strokeLinecap="round" />
                <path d={h.d} fill="none" stroke="#ffffff" strokeOpacity="0.35" strokeWidth="2.4" strokeLinecap="round" strokeDasharray="6 18" className={flow} transform="translate(-3 0)" />
              </g>
              <Raised x={h.x - 13} y={30} w={26} h={20} t={8} face={url("steel")} top="#f6f8fc" side="#5d6676" rx={3}>
                <rect x={h.x - 13} y={38} width="26" height="3" fill="#3a4252" opacity="0.6" />
              </Raised>
            </g>
          ))}
        </g>
        <Raised x={70} y={H - 26} w={120} h={14} t={5} face="#121418" top="#2e333c" side="#050607" rx={2} />
        <Raised x={L - 190} y={H - 26} w={120} h={14} t={5} face="#121418" top="#2e333c" side="#050607" rx={2} />
        <Led x={L - 28} y={34} w={6} h={4} state={ctx.state} />
        <rect width={L} height={H} rx="8" fill={url("spec")} opacity="0.5" />
        <Outline L={L} H={H} rx={8} line="#9fb4d6" opacity={0.2} />
      </g>
    </>
  );
}

const CARDS: Record<GpuArtKind, (props: { ctx: ArtCtx }) => ReactNode> = {
  rtx2060: Rtx2060,
  rtx3060: Rtx3060,
  rtx4090: Rtx4090,
  rtx5090: Rtx5090,
  l40s: L40s,
  a100: A100,
  h100: H100,
  b200: B200,
};

/** The card for `kind`, with the shared defs, inside the showcase's own <svg>. */
export function GpuCard({ kind, ctx }: { kind: GpuArtKind; ctx: ArtCtx }) {
  const Card = CARDS[kind];
  return (
    <>
      <defs>
        <SharedDefs ctx={ctx} />
      </defs>
      <Card ctx={ctx} />
    </>
  );
}
