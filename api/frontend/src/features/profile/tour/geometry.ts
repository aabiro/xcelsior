/**
 * Where the tour's spotlight and callout go. Pure: every figure is in
 * viewport pixels and comes in as an argument, so the rules can be tested
 * without a browser.
 *
 * The spotlight is the target with a little room around it. On a wide screen
 * the callout sits beside it when there is room; otherwise (and always on a
 * phone) below it, or above it, or, for a target too tall for both, pinned to
 * the bottom of the screen. The callout never leaves the screen.
 */

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface Size {
  w: number;
  h: number;
}

/** The viewport, and how much of its top the site's sticky bar covers. */
export interface Frame {
  w: number;
  h: number;
  inset: number;
}

export type Side = "right" | "left" | "below" | "above" | "over";

/** Room between the target and the spotlight's edge. */
export const PAD = 8;
/** Between the spotlight and the callout. */
export const GAP = 14;
/** The callout's least distance from the screen's edge. */
export const EDGE = 12;
/** Narrower than this, the callout goes above or below, never beside. */
export const SIDE_MIN_WIDTH = 760;
/** A tall target keeps at least this much of itself lit. */
const MIN_SPOT = 96;

function clamp(n: number, lo: number, hi: number): number {
  return Math.min(Math.max(n, lo), Math.max(lo, hi));
}

export function padded(r: Box): Box {
  return { x: r.x - PAD, y: r.y - PAD, w: r.w + 2 * PAD, h: r.h + 2 * PAD };
}

function fitsRight(spot: Box, f: Frame, card: Size): boolean {
  return f.w >= SIDE_MIN_WIDTH && spot.x + spot.w + GAP + card.w <= f.w - EDGE;
}

function fitsLeft(spot: Box, f: Frame, card: Size): boolean {
  return f.w >= SIDE_MIN_WIDTH && spot.x - GAP - card.w >= EDGE;
}

export interface Plan {
  /** Where the spotlight's top should sit once the page has scrolled. */
  top: number;
  /** The tallest the spotlight may be: a tall section shows its top part. */
  maxH: number;
  /** Where the callout goes first. */
  side: Side;
}

/** How to show a target of this size: where it should land on screen, and where its callout goes. */
export function planStop(target: Box, f: Frame, card: Size): Plan {
  const spot = padded(target);
  const top = f.inset + EDGE;
  const room = Math.max(0, f.h - EDGE - top);
  const side = fitsRight(spot, f, card) ? "right" : fitsLeft(spot, f, card) ? "left" : null;
  if (side) {
    const h = Math.min(spot.h, room);
    return { top: top + Math.max(0, (room - h) / 2), maxH: Math.max(MIN_SPOT, room), side };
  }
  const maxH = Math.max(MIN_SPOT, room - GAP - card.h);
  const pair = Math.min(spot.h, maxH) + GAP + card.h;
  return { top: top + Math.max(0, (room - pair) / 2), maxH, side: "below" };
}

/** The scroll position that lands the target where the plan wants it, within what the page can scroll. */
export function scrollFor(target: Box, plan: Plan, scrollY: number, maxScroll: number): number {
  return Math.round(clamp(scrollY + target.y - PAD - plan.top, 0, maxScroll));
}

/** The spotlight around a target: padded, and no taller than the plan allows. */
export function spotFor(target: Box, maxH: number): Box {
  const s = padded(target);
  return { ...s, h: Math.min(s.h, maxH) };
}

/** Where the callout goes for this spotlight: the plan's side when it fits, else the next that does. */
export function placeCard(spot: Box, f: Frame, card: Size, prefer: Side): { x: number; y: number; side: Side } {
  const right = f.w - EDGE;
  const bottom = f.h - EDGE;
  const x = (at: number) => clamp(at, EDGE, right - card.w);
  const y = (at: number) => clamp(at, EDGE, bottom - card.h);
  const midX = spot.x + spot.w / 2 - card.w / 2;
  const midY = spot.y + spot.h / 2 - card.h / 2;
  const fits: Record<Exclude<Side, "over">, boolean> = {
    right: fitsRight(spot, f, card),
    left: fitsLeft(spot, f, card),
    below: spot.y + spot.h + GAP + card.h <= bottom,
    above: spot.y - GAP - card.h >= EDGE,
  };
  const order: Exclude<Side, "over">[] =
    prefer === "right" || prefer === "left"
      ? [prefer, prefer === "right" ? "left" : "right", "below", "above"]
      : ["below", "above", "right", "left"];
  for (const side of order) {
    if (!fits[side]) continue;
    switch (side) {
      case "right":
        return { x: spot.x + spot.w + GAP, y: y(midY), side };
      case "left":
        return { x: spot.x - GAP - card.w, y: y(midY), side };
      case "below":
        return { x: x(midX), y: y(spot.y + spot.h + GAP), side };
      case "above":
        return { x: x(midX), y: y(spot.y - GAP - card.h), side };
    }
  }
  return { x: x(midX), y: y(bottom - card.h), side: "over" };
}
