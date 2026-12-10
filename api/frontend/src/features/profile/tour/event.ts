/**
 * Starting the profile tour from anywhere, and remembering that the owner has
 * seen it. The tour on the owner's own profile listens for the event; another
 * page (or the Tour button) sends it. A tour is remembered per handle in this
 * browser; when storage is blocked nothing is remembered and nothing breaks.
 */

export const PROFILE_TOUR_EVENT = "xcelsior:profile-tour";

/** Set on the document while the tour is open (an empty section shows its sample then). */
export const TOUR_OPEN_ATTR = "data-profile-tour";

/** Kept per handle: the tour opened once on this browser. */
export const TOUR_SEEN_KEY = "xcelsior-profile-tour:";

/** With a handle, only that profile's tour starts; without one, whichever profile is open. */
export interface ProfileTourDetail {
  handle?: string;
}

/** Ask the open profile page to start its tour. */
export function requestProfileTour(handle?: string): void {
  const detail: ProfileTourDetail = handle ? { handle } : {};
  window.dispatchEvent(new CustomEvent(PROFILE_TOUR_EVENT, { detail }));
}

/**
 * Whether the tour should open by itself for `handle`: not when this browser
 * has shown it before, and not when storage cannot remember that it did (a
 * tour that came back on every visit would be worse than none).
 */
export function tourDue(handle: string): boolean {
  try {
    return window.localStorage.getItem(`${TOUR_SEEN_KEY}${handle}`) === null;
  } catch {
    return false;
  }
}

export function markTourSeen(handle: string): void {
  try {
    window.localStorage.setItem(`${TOUR_SEEN_KEY}${handle}`, "1");
  } catch {
    // Blocked storage: the tour simply is not remembered.
  }
}
