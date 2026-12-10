/**
 * What the tour points at, in page order, and what it says at each stop. A
 * stop is an element marked `data-tour="<target>"`; a stop whose element is
 * not on the page (no protection yet, the pod still loading, a section this
 * profile does not have) is left out.
 */
import type { Translate } from "../text";

export type TourTarget =
  | "card"
  | "edit"
  | "road"
  | "rack"
  | "tray"
  | "levels"
  | "gpus"
  | "record"
  | "protection"
  | "reviews"
  | "share"
  | "start";

export interface TourStep {
  target: TourTarget;
  title: string;
  body: string;
  /** Read after the page loads (the pod): an opening tour waits a moment for it. */
  wait?: boolean;
}

/**
 * The stops for a host's profile, or for an owner with no machine yet (the
 * card, Edit, the road ahead, and how to start hosting).
 */
export function tourSteps(t: Translate, host: boolean): TourStep[] {
  if (!host) {
    return [
      { target: "card", title: t("profile.tour.card_title"), body: t("profile.tour.card_body_new") },
      { target: "edit", title: t("profile.tour.edit_title"), body: t("profile.tour.edit_body") },
      { target: "road", title: t("profile.tour.ahead_title"), body: t("profile.tour.ahead_body") },
      { target: "start", title: t("profile.tour.start_title"), body: t("profile.tour.start_body") },
    ];
  }
  return [
    { target: "card", title: t("profile.tour.card_title"), body: t("profile.tour.card_body") },
    { target: "edit", title: t("profile.tour.edit_title"), body: t("profile.tour.edit_body") },
    { target: "road", title: t("profile.tour.road_title"), body: t("profile.tour.road_body") },
    { target: "rack", title: t("profile.tour.rack_title"), body: t("profile.tour.rack_body"), wait: true },
    { target: "tray", title: t("profile.tour.tray_title"), body: t("profile.tour.tray_body") },
    { target: "levels", title: t("profile.tour.levels_title"), body: t("profile.tour.levels_body") },
    { target: "gpus", title: t("profile.tour.gpus_title"), body: t("profile.tour.gpus_body") },
    { target: "record", title: t("profile.tour.record_title"), body: t("profile.tour.record_body") },
    { target: "protection", title: t("profile.tour.protection_title"), body: t("profile.tour.protection_body") },
    { target: "reviews", title: t("profile.tour.reviews_title"), body: t("profile.tour.reviews_body") },
    { target: "share", title: t("profile.tour.share_title"), body: t("profile.tour.share_body") },
  ];
}

/** The element a stop points at, when it is on the page. */
export function findTarget(target: TourTarget): HTMLElement | null {
  if (typeof document === "undefined") return null;
  return document.querySelector<HTMLElement>(`[data-tour="${target}"]`);
}

/** The stops whose element is on the page now, in order. */
export function presentSteps(steps: readonly TourStep[]): TourStep[] {
  return steps.filter((s) => findTarget(s.target) !== null);
}

/**
 * The stop to move to from `from`: the next (or previous) one that is on the
 * page, or null at either end. `from` may itself have left the page.
 */
export function stepFrom(steps: readonly TourStep[], present: readonly TourStep[], from: TourTarget | null, dir: 1 | -1): TourStep | null {
  const order = (target: TourTarget) => steps.findIndex((s) => s.target === target);
  const at = from ? order(from) : -1;
  if (dir > 0) return present.find((s) => order(s.target) > at) ?? null;
  for (let i = present.length - 1; i >= 0; i--) if (order(present[i].target) < at) return present[i];
  return null;
}
