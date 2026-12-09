/**
 * The record calendar: 35 weeks by 7 days of hours served, as the design draws
 * it. Pure, so the level and pause rules can be tested on their own.
 */
import type { ProfileRecord } from "@/lib/profile-api";

export const WEEKS = 35;
export const DAYS = WEEKS * 7;

export type CellLevel = 0 | 1 | 2 | 3 | 4;

export interface CalendarCell {
  /** Null for a padding cell before the host's record starts. */
  day: string | null;
  hours: number;
  paused: boolean;
  level: CellLevel;
  /** Column, oldest first: the reveal runs column by column. */
  week: number;
}

/**
 * The design's five levels are hours of a 24-hour day: none, under 9, under
 * 14, under 19, and more. A host with several GPUs serves more than 24 GPU
 * hours a day, so the scale stretches to the busiest day in view when that
 * is above 24; a one-GPU host reads exactly as the design does.
 */
export function levelOf(hours: number, scale = 24): CellLevel {
  if (hours <= 0) return 0;
  const r = (hours / scale) * 24;
  if (r < 9) return 1;
  if (r < 14) return 2;
  if (r < 19) return 3;
  return 4;
}

/**
 * The last 245 days, oldest first, in columns of seven. A paused day keeps
 * level 0 and is flagged, so it is drawn frozen rather than as a missed day.
 */
export function calendarCells(days: ProfileRecord["days"]): CalendarCell[] {
  const recent = days.slice(-DAYS);
  const pad = DAYS - recent.length;
  const scale = Math.max(24, ...recent.map((d) => (d.paused ? 0 : d.hours)));
  const cells: CalendarCell[] = [];
  for (let i = 0; i < DAYS; i++) {
    const week = Math.floor(i / 7);
    if (i < pad) {
      cells.push({ day: null, hours: 0, paused: false, level: 0, week });
      continue;
    }
    const d = recent[i - pad];
    const hours = d.paused ? 0 : Math.max(0, d.hours);
    cells.push({ day: d.day, hours, paused: d.paused, level: d.paused ? 0 : levelOf(hours, scale), week });
  }
  return cells;
}

/** Where each month's label sits: the column holding that month's first day in view. */
export function monthColumns(cells: CalendarCell[]): { month: string; week: number }[] {
  const out: { month: string; week: number }[] = [];
  let last = "";
  for (const c of cells) {
    if (!c.day) continue;
    const m = c.day.slice(0, 7);
    if (m !== last) {
      // a month that starts in the last day or two of a column is labelled from the next one
      if (!out.length || c.week > out[out.length - 1].week) out.push({ month: m, week: c.week });
      last = m;
    }
  }
  return out;
}

/** The pause line: how many days were paused in view, and the month most of them fell in. */
export function pauseSummary(cells: CalendarCell[]): { days: number; month: string | null } {
  const byMonth = new Map<string, number>();
  let days = 0;
  for (const c of cells) {
    if (!c.paused || !c.day) continue;
    days++;
    const m = c.day.slice(0, 7);
    byMonth.set(m, (byMonth.get(m) ?? 0) + 1);
  }
  if (!days) return { days: 0, month: null };
  const [month, n] = [...byMonth.entries()].sort((a, b) => b[1] - a[1])[0];
  return { days, month: n === days ? month : null };
}
