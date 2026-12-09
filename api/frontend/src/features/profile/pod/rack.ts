/**
 * The pod rack's rules, as pure functions: how the rack grows, what a move
 * does, what a pod level is, which actions a GPU offers its owner and a
 * visitor, and what a launch can cost at most. The server keeps the same
 * rules (`hosts/pod.py`); these let the page answer at once and roll back if
 * the server disagrees.
 */
import type { GpuState, Pod, PodGpu } from "@/lib/profile-api";

export const BAYS_MIN = 4;
export const BAYS_MAX = 8;
export const POD_LEVELS = [2, 4, 8] as const;
export type PodLevel = 0 | (typeof POD_LEVELS)[number];

/** How long a launch from the rack may run before it stops itself, in hours. */
export const STOP_HOURS = [1, 4, 12, 24] as const;

export interface Layout {
  bays: (string | null)[];
  tray: string[];
}

// ── the rack ──────────────────────────────────────────────────────────────

/** Four bays, then one empty bay past the last filled one, up to eight. */
export function bayCount(bays: readonly (string | null)[]): number {
  let last = -1;
  bays.forEach((id, i) => {
    if (id) last = i;
  });
  return Math.max(BAYS_MIN, Math.min(BAYS_MAX, last + 2));
}

/** The bays cut or padded to the length the rack has with these GPUs in it. */
export function fitBays(bays: readonly (string | null)[]): (string | null)[] {
  const len = bayCount(bays);
  const out = bays.slice(0, len).map((id) => id ?? null);
  while (out.length < len) out.push(null);
  return out;
}

/**
 * Put a GPU in a bay. From another bay the two swap; from the tray it moves
 * in and whatever was in the bay goes back to the tray.
 */
export function placeGpu(layout: Layout, id: string, bay: number): Layout {
  if (!Number.isInteger(bay) || bay < 0 || bay >= BAYS_MAX) return layout;
  const bays = layout.bays.slice();
  while (bays.length <= bay) bays.push(null);
  const from = bays.indexOf(id);
  if (from === bay) return layout;
  const there = bays[bay] ?? null;
  let tray = layout.tray.slice();
  if (from >= 0) {
    bays[from] = there;
    bays[bay] = id;
  } else {
    tray = tray.filter((x) => x !== id);
    if (there) tray.push(there);
    bays[bay] = id;
  }
  return { bays: fitBays(bays), tray };
}

/** Take a GPU out of the rack and back to the tray. */
export function unrackGpu(layout: Layout, id: string): Layout {
  if (!layout.bays.includes(id)) return layout;
  return {
    bays: fitBays(layout.bays.map((x) => (x === id ? null : x))),
    tray: [...layout.tray.filter((x) => x !== id), id],
  };
}

/** Move a racked GPU one bay up (-1) or down (+1), swapping with its neighbour. */
export function moveGpu(layout: Layout, id: string, delta: -1 | 1): Layout {
  const from = layout.bays.indexOf(id);
  if (from < 0) return layout;
  const to = from + delta;
  if (to < 0 || to >= layout.bays.length) return layout;
  return placeGpu(layout, id, to);
}

/** The first empty bay, a new bay when every bay is full and the rack can grow, else -1. */
export function firstEmptyBay(bays: readonly (string | null)[]): number {
  const empty = bays.indexOf(null);
  if (empty >= 0) return empty;
  return bays.length < BAYS_MAX ? bays.length : -1;
}

export function sameLayout(a: Layout, b: Layout): boolean {
  return a.bays.length === b.bays.length && a.bays.every((x, i) => x === b.bays[i]) && a.tray.join() === b.tray.join();
}

// ── pod levels ────────────────────────────────────────────────────────────

/** 2, 4 or 8 verified GPUs racked; 0 below two. */
export function podLevel(count: number): PodLevel {
  return count >= 8 ? 8 : count >= 4 ? 4 : count >= 2 ? 2 : 0;
}

/** The level a change reached, when it is higher than before; null otherwise. */
export function levelGained(before: number, after: number): PodLevel | null {
  const a = podLevel(after);
  return a > podLevel(before) ? a : null;
}

/** The next level up from `count`, or null at a full rack. */
export function nextLevel(count: number): PodLevel | null {
  return POD_LEVELS.find((n) => n > count) ?? null;
}

// ── what a GPU is doing ───────────────────────────────────────────────────

export type StateGroup = "available" | "in_use" | "not_available";

export function stateGroup(state: GpuState): StateGroup {
  return state === "idle" ? "available" : state === "busy" ? "in_use" : "not_available";
}

/** The legend's counts, over the racked GPUs only. */
export function legendCounts(pod: Pick<Pod, "bays" | "gpus">): Record<StateGroup, number> {
  const counts: Record<StateGroup, number> = { available: 0, in_use: 0, not_available: 0 };
  for (const id of pod.bays) {
    const gpu = id ? pod.gpus[id] : undefined;
    if (gpu) counts[stateGroup(gpu.state)] += 1;
  }
  return counts;
}

/** A visitor can launch it: free, and the rate card has a price for it. */
export function launchable(gpu: Pick<PodGpu, "state" | "rate_micros_per_hour">): boolean {
  return gpu.state === "idle" && (gpu.rate_micros_per_hour.on_demand !== null || gpu.rate_micros_per_hour.spot !== null);
}

/**
 * The GPU a "Launch a GPU" button lands on: the one asked for when it is
 * racked and free, else the first free one in bay order, else null.
 */
export function firstFreeGpu(pod: Pick<Pod, "bays" | "gpus">, prefer?: string | null): string | null {
  const racked = pod.bays.filter((id): id is string => !!id && !!pod.gpus[id]);
  if (prefer && racked.includes(prefer) && launchable(pod.gpus[prefer])) return prefer;
  return racked.find((id) => launchable(pod.gpus[id])) ?? null;
}

/** Where a launch request lands on the rack: which card is selected, whether its launch panel opens, or that none is free. */
export interface LaunchAim {
  sel: string | null;
  launchFor: string | null;
  noneFree: boolean;
}

/**
 * The card asked for when it is free; when it is racked but busy, that card
 * alone, so a renter can ask to hear when it is free; otherwise the first free
 * card, or "none free". The owner sees the card but no launch panel.
 */
export function launchAim(pod: Pick<Pod, "bays" | "gpus">, prefer: string | null, isOwner: boolean): LaunchAim {
  const asked = prefer ? pod.gpus[prefer] : undefined;
  if (prefer && asked && pod.bays.includes(prefer) && !launchable(asked)) {
    return { sel: prefer, launchFor: null, noneFree: false };
  }
  const id = firstFreeGpu(pod, prefer);
  if (id) return { sel: id, launchFor: isOwner ? null : id, noneFree: false };
  return { sel: null, launchFor: null, noneFree: true };
}

// ── actions ───────────────────────────────────────────────────────────────

export type OwnerAction = "pause" | "resume" | "pause_after" | "keep_renting" | "move_up" | "move_down" | "take_out" | "rack";
export type VisitorAction = "launch" | "open_terminal" | "notify" | "sign_in_to_notify";

/** What the owner can do with one of their GPUs, and which of those are out of reach right now. */
export function ownerActions(
  gpu: Pick<PodGpu, "gpu_device_id" | "state" | "pause_pending">,
  layout: Layout,
): { key: OwnerAction; disabled: boolean }[] {
  const out: { key: OwnerAction; disabled: boolean }[] = [];
  if (gpu.state === "idle") out.push({ key: "pause", disabled: false });
  if (gpu.state === "paused") out.push({ key: "resume", disabled: false });
  if (gpu.state === "busy") out.push({ key: gpu.pause_pending ? "keep_renting" : "pause_after", disabled: false });
  const bay = layout.bays.indexOf(gpu.gpu_device_id);
  if (bay >= 0) {
    out.push({ key: "move_up", disabled: bay === 0 });
    out.push({ key: "move_down", disabled: bay >= layout.bays.length - 1 });
    out.push({ key: "take_out", disabled: false });
  } else {
    out.push({ key: "rack", disabled: firstEmptyBay(layout.bays) < 0 });
  }
  return out;
}

/** What a visitor can do with a racked GPU. The owner never sees these. */
export function visitorActions(
  gpu: Pick<PodGpu, "state" | "mine" | "rate_micros_per_hour">,
  opts: { signedIn: boolean },
): VisitorAction[] {
  if (gpu.state === "idle") return launchable(gpu) ? ["launch"] : [];
  if (gpu.state === "busy" && gpu.mine) return ["open_terminal"];
  if (gpu.state === "verify") return [];
  return [opts.signedIn ? "notify" : "sign_in_to_notify"];
}

// ── money and time ────────────────────────────────────────────────────────

/** The most a launch can cost: the hourly rate for the hours it may run, in integer micros. */
export function maxCostMicros(rateMicrosPerHour: number, hours: number): number {
  return Math.round(rateMicrosPerHour) * Math.round(hours);
}

/** "$0.49" / "0,49 $": dollars and cents from integer micros. The symbol only. */
export function formatMicros(micros: number, locale: string): string {
  const cents = Math.round(micros / 10_000);
  return new Intl.NumberFormat(locale === "fr" ? "fr-CA" : "en-CA", {
    style: "currency",
    currency: "CAD",
    currencyDisplay: "narrowSymbol",
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(cents / 100);
}

/** "1:04:09": how long a job has run. */
export function hms(ms: number): string {
  const t = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const s = t % 60;
  return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

// ── a launch, from the instance's own status ─────────────────────────────

export type LaunchPhase = 0 | 1 | 2 | "running" | "ended";

/**
 * Where a launch is, read from the instance the API returns: placing it
 * (queued, assigned), pulling the image (leased, or starting before the
 * worker registered a container), starting it (a container exists, SSH not
 * yet up), running (the worker reports running once SSH is ready), or ended
 * without running.
 */
export function launchPhase(instance: { status: string; container_id?: string | null; container_name?: string | null }): LaunchPhase {
  switch (instance.status) {
    case "queued":
    case "assigned":
      return 0;
    case "leased":
      return 1;
    case "starting":
    case "restarting":
      return instance.container_id || instance.container_name ? 2 : 1;
    case "running":
      return "running";
    default:
      return "ended";
  }
}

// ── art ───────────────────────────────────────────────────────────────────

/** Seven curved blades around (cx, cy), the rack card's fan. */
export function fanPath(cx: number, cy: number): string {
  const f = (n: number) => n.toFixed(1);
  return Array.from({ length: 7 }, (_, i) => {
    const a = (i / 7) * 2 * Math.PI;
    return (
      `M${f(cx + 3 * Math.cos(a))} ${f(cy + 3 * Math.sin(a))}` +
      `Q${f(cx + 7.5 * Math.cos(a + 0.2))} ${f(cy + 7.5 * Math.sin(a + 0.2))} ${f(cx + 9.8 * Math.cos(a + 0.8))} ${f(cy + 9.8 * Math.sin(a + 0.8))}`
    );
  }).join("");
}
