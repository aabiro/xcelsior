/**
 * The partner's fleet as the design draws it: racks of up to eight nodes, a
 * node per machine (a machine with more than eight GPUs takes several rows),
 * a cell per GPU. Built only from the GPUs `/pod` returns; nothing is
 * invented to fill a rack.
 */
import type { PodGpu } from "@/lib/profile-api";

export const NODE_GPUS = 8;
export const RACK_NODES = 8;
export const RACKS_PER_ROW = 4;

/** In use, available now, or not taking jobs (paused, held, verifying, off, draining, the owner's own use). */
export type Tone = "busy" | "free" | "out";

export function toneOf(gpu: PodGpu, draining = false): Tone {
  if (gpu.state === "busy") return "busy";
  if (gpu.state === "idle" && !draining) return "free";
  return "out";
}

export interface FleetNode {
  key: string;
  /** The machine's id, which the owner's host list and drain call use. */
  hostId: string;
  /** The machine's name, as its owner named it. */
  host: string;
  /** 1-based row of this machine, and how many rows it takes. */
  part: number;
  parts: number;
  gpus: PodGpu[];
  rack: number;
  /** Row inside its rack, from 0. */
  slot: number;
}

export interface FleetRack {
  index: number;
  nodes: FleetNode[];
  /** The model most of its GPUs are, or null when none is the majority. */
  model: string | null;
  busy: number;
  total: number;
}

export interface Fleet {
  racks: FleetRack[];
  nodes: FleetNode[];
  counts: Record<Tone, number> & { total: number; machines: number };
  /** Models by count, most first. */
  models: [string, number][];
}

function modelsOf(gpus: PodGpu[]): [string, number][] {
  const m = new Map<string, number>();
  for (const g of gpus) m.set(g.model, (m.get(g.model) ?? 0) + 1);
  return [...m.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
}

/** The model that more than half of `gpus` are, else null. */
export function majorityModel(gpus: PodGpu[]): string | null {
  const [top] = modelsOf(gpus);
  return top && top[1] * 2 > gpus.length ? top[0] : null;
}

/**
 * One node per machine (keyed by host id, so two machines sharing a name stay
 * apart), in name order; a machine with more than eight GPUs takes more rows.
 * `drainingHosts` holds host ids.
 */
export function buildFleet(gpus: PodGpu[], drainingHosts: ReadonlySet<string> = new Set()): Fleet {
  const byHost = new Map<string, PodGpu[]>();
  for (const g of gpus) {
    const list = byHost.get(g.host_id) ?? [];
    list.push(g);
    byHost.set(g.host_id, list);
  }
  const nameOf = (id: string) => byHost.get(id)![0].host_name || id;
  const hosts = [...byHost.keys()].sort(
    (a, b) => nameOf(a).localeCompare(nameOf(b), undefined, { numeric: true }) || a.localeCompare(b),
  );
  const nodes: FleetNode[] = [];
  for (const hostId of hosts) {
    const list = byHost
      .get(hostId)!
      .slice()
      .sort((a, b) => a.model.localeCompare(b.model) || a.gpu_device_id.localeCompare(b.gpu_device_id));
    const parts = Math.ceil(list.length / NODE_GPUS);
    for (let p = 0; p < parts; p++) {
      const i = nodes.length;
      nodes.push({
        key: `${hostId}#${p}`,
        hostId,
        host: nameOf(hostId),
        part: p + 1,
        parts,
        gpus: list.slice(p * NODE_GPUS, (p + 1) * NODE_GPUS),
        rack: Math.floor(i / RACK_NODES),
        slot: i % RACK_NODES,
      });
    }
  }
  const racks: FleetRack[] = [];
  for (const n of nodes) {
    const rack = racks[n.rack] ?? (racks[n.rack] = { index: n.rack, nodes: [], model: null, busy: 0, total: 0 });
    rack.nodes.push(n);
  }
  for (const r of racks) {
    const all = r.nodes.flatMap((n) => n.gpus);
    r.total = all.length;
    r.busy = all.filter((g) => g.state === "busy").length;
    r.model = majorityModel(all);
  }
  const counts = { busy: 0, free: 0, out: 0, total: gpus.length, machines: hosts.length };
  for (const g of gpus) counts[toneOf(g, drainingHosts.has(g.host_id))]++;
  return { racks, nodes, counts, models: modelsOf(gpus) };
}

/** "RACK A" … "RACK Z", then "RACK 27" onward. */
export function rackName(index: number): string {
  return index < 26 ? String.fromCharCode(65 + index) : String(index + 1);
}

// ── geometry (the design's 1136 × 552 drawing for four racks of eight nodes) ──

export const RACK_W = 266;
export const RACK_STEP = 290;
export const NODE_TOP = 76;
export const NODE_STEP = 56;
const ROW_GAP = 40;

export function rowHeight(nodes: number): number {
  return NODE_TOP + nodes * NODE_STEP + 28;
}

export interface RackBox {
  rack: FleetRack;
  x0: number;
  y0: number;
  /** Rows of nodes this rack's row is drawn for (the tallest rack in its row). */
  rows: number;
}

export function layout(fleet: Fleet): { boxes: RackBox[]; width: number; height: number } {
  const boxes: RackBox[] = [];
  let y0 = 0;
  for (let start = 0; start < fleet.racks.length; start += RACKS_PER_ROW) {
    const row = fleet.racks.slice(start, start + RACKS_PER_ROW);
    const rows = Math.max(...row.map((r) => r.nodes.length));
    row.forEach((rack, col) => boxes.push({ rack, x0: col * RACK_STEP, y0, rows }));
    y0 += rowHeight(rows) + ROW_GAP;
  }
  const cols = Math.min(RACKS_PER_ROW, Math.max(1, fleet.racks.length));
  return { boxes, width: cols * RACK_STEP - 24, height: Math.max(0, y0 - ROW_GAP) };
}

/** The screw holes down both rails of a rack. */
export function railHoles(x0: number, y0: number, rows: number): string {
  const railH = NODE_TOP + rows * NODE_STEP - 2;
  const n = Math.floor((railH - 12) / 11);
  let d = "";
  for (let i = 0; i < n; i++) {
    const y = y0 + 14 + i * 11;
    d += `M${x0 + 3} ${y}h6v4h-6zM${x0 + 257} ${y}h6v4h-6z`;
  }
  return d;
}
