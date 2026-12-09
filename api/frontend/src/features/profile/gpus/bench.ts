/**
 * A benchmark figure against its model's median on Xcelsior. Bars run to 1.3
 * times the median, so the median mark sits at the same place on every bar
 * and a card 30% above it fills the bar.
 */

export const BAR_SPAN = 1.3;

/** Where the median mark sits on a bar, in percent. */
export const MEDIAN_AT = 100 / BAR_SPAN;

export interface PerfBar {
  /** Bar fill in percent, 0-100; null without a median to compare with. */
  fill: number | null;
  /** Percent above (+) or below (-) the median, whole; null without both figures. */
  delta: number | null;
}

export function perfBar(value: number | null, median: number | null): PerfBar {
  if (value === null || median === null || !(median > 0)) return { fill: null, delta: null };
  return {
    fill: Math.max(0, Math.min(100, Math.round((value / (median * BAR_SPAN)) * 100))),
    delta: Math.round((value / median - 1) * 100),
  };
}

/** The sign a delta reads with: "+", "−" (a real minus) or "±". */
export function deltaSign(delta: number): string {
  return delta > 0 ? "+" : delta < 0 ? "−" : "±";
}

/** A disk size as drives are sold ("1.2 TB", "480 GB") from the GiB the worker
 *  measured, the way the API phrases the disk's total. Null when unknown. */
export function driveSize(gib: number | null | undefined): { n: number; unit: "tb" | "gb" } | null {
  if (typeof gib !== "number" || !Number.isFinite(gib) || gib < 0) return null;
  const gb = (gib * 1024 ** 3) / 1000 ** 3;
  return gb >= 1000 ? { n: Math.round(gb / 100) / 10, unit: "tb" } : { n: Math.round(gb), unit: "gb" };
}
