"use client";

import { createContext, useContext } from "react";

/**
 * True when a profile sits inside the app's chrome (someone signed in). The
 * site's own bar comes with the site footer and its legal line; the app's
 * chrome has none, so the profile's footer carries that line itself.
 */
export const ProfileInApp = createContext(false);

export function useProfileInApp(): boolean {
  return useContext(ProfileInApp);
}
