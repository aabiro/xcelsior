"use client";

import dynamic from "next/dynamic";
import { MarketingShell } from "@/components/marketing/MarketingShell";
import { useAuth } from "@/lib/auth";
import { ProfileInApp } from "@/features/profile/chrome";

// The app's chrome loads only for someone signed in; a visitor never downloads it.
const ProfileAppShell = dynamic(() => import("./profile-app-shell"));

/**
 * The chrome around a profile. The server saw a session cookie or not; until
 * the session check answers that decides, and a cookie that turns out to be
 * stale falls back to the site's bar. Profile routes start the check on mount
 * (lib/session-routes.ts), so the server and the first client render agree.
 */
export function ProfileShell({ signedIn, children }: { signedIn: boolean; children: React.ReactNode }) {
  const { user, loading } = useAuth();
  const inApp = signedIn && (loading || !!user);
  return inApp ? (
    <ProfileInApp.Provider value>
      <ProfileAppShell>{children}</ProfileAppShell>
    </ProfileInApp.Provider>
  ) : (
    <MarketingShell>{children}</MarketingShell>
  );
}
