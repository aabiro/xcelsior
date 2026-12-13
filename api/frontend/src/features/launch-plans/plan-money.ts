/**
 * A plan's amounts, stated one way on the plan page and in the list of plans.
 *
 * Money arrives as integer micros. A small limit must read exactly as the
 * agent said it ("$0.0133", not "$0.01"), so up to six places are kept; the
 * rate is a per-hour figure and the copy around it says "/hr".
 */
import type { LaunchPlanSpendCap } from "@/lib/api";
import type { Locale } from "@/lib/locale";
import { CURRENCY } from "@/lib/currency";

const MICROS_FORMAT: Intl.NumberFormatOptions = {
  style: "currency",
  currency: CURRENCY,
  minimumFractionDigits: 2,
  maximumFractionDigits: 6,
};
export const CAD_MICROS = new Intl.NumberFormat("en-CA", MICROS_FORMAT);
const CAD_MICROS_FR = new Intl.NumberFormat("fr-CA", MICROS_FORMAT);

const numberLocale = (locale: Locale) => (locale === "fr" ? "fr-CA" : "en-CA");

export function positiveMicros(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

export function formatPlanMicros(micros: number, locale: Locale): string {
  return (locale === "fr" ? CAD_MICROS_FR : CAD_MICROS).format(micros / 1_000_000);
}

/**
 * How long a spending limit lasts and the rate it was quoted at, ready for
 * `dash.launch_plan.spend_limit_runway`; null when either is unknown.
 */
export function planRunway(
  spendCap: LaunchPlanSpendCap | null | undefined,
  locale: Locale,
): { minutes: string; rate: string } | null {
  const minutes = spendCap?.runway_minutes;
  const rate = positiveMicros(spendCap?.hourly_burn_micros);
  if (typeof minutes !== "number" || !Number.isFinite(minutes) || !rate) return null;
  return {
    minutes: new Intl.NumberFormat(numberLocale(locale), {
      maximumFractionDigits: minutes < 10 ? 1 : 0,
    }).format(minutes),
    rate: formatPlanMicros(rate, locale),
  };
}

/** "in 52 minutes", "3 hours ago": a plan's expiry or decision, relative to now. */
export function relativeTime(iso: string | null | undefined, locale: Locale, now = Date.now()): string {
  if (!iso) return "—";
  const at = Date.parse(iso);
  if (!Number.isFinite(at)) return "—";
  const minutes = (at - now) / 60_000;
  const format = new Intl.RelativeTimeFormat(numberLocale(locale), { numeric: "auto" });
  if (Math.abs(minutes) < 90) return format.format(Math.round(minutes), "minute");
  const hours = minutes / 60;
  if (Math.abs(hours) < 36) return format.format(Math.round(hours), "hour");
  return format.format(Math.round(hours / 24), "day");
}
