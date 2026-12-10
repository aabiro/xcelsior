"use client";

/**
 * A profile whose server read could not see who is asking. The request held
 * only the 30-day refresh cookie, so the page server read the profile as a
 * stranger: an owner saw their public page as a visitor would, and their
 * private one as not found. The server must not renew the session itself (a
 * rotation it cannot hand back to the browser would sign the person out), so
 * once the browser has renewed it this reads the profile again as the person
 * and shows that; until then it shows what the server read, or nothing.
 */
import { useEffect, useState, type ReactNode } from "react";
import { useAuth } from "@/lib/auth";
import { profileApi, type PublicProfile } from "@/lib/profile-api";
import ProfilePage from "./ProfilePage";

export default function ProfileReread({
  handle,
  initial,
  fallback,
}: {
  handle: string;
  /** What the server read as a stranger; null when that read found nothing. */
  initial: PublicProfile | null;
  /** Shown when the second read finds nothing either. */
  fallback: ReactNode;
}) {
  const { user, loading } = useAuth();
  const [fresh, setFresh] = useState<PublicProfile | null>(null);
  const [settled, setSettled] = useState(false);

  useEffect(() => {
    if (loading || !user) return;
    let live = true;
    profileApi.get(handle).then(
      (profile) => {
        if (!live) return;
        setFresh(profile);
        setSettled(true);
      },
      () => live && setSettled(true),
    );
    return () => {
      live = false;
    };
  }, [handle, loading, user]);

  const shown = fresh ?? initial;
  // Signed out after all (the refresh cookie was stale): the stranger's read stands.
  const known = settled || (!loading && !user);
  // A new key when the person's own read lands, so nothing held from the stranger's read carries over.
  if (shown) return <ProfilePage key={fresh ? `${shown.handle}:viewer` : shown.handle} initial={shown} />;
  if (!known) return <div className="site-container" aria-busy="true" data-testid="profile-reread" />;
  return <>{fallback}</>;
}
