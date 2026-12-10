import { headers } from "next/headers";
import { holdsSessionCookie } from "@/lib/profile-server";
import "@/components/marketing/dashboard-theme.css";
import { ProfileShell } from "./profile-shell";

/**
 * Profiles (/@handle) and the admins' sample profiles. Someone signed in sees
 * them inside the app, with the sidebar as a rail, so their Profile link does
 * not drop them out of it; a visitor sees the site's own bar. Decided from the
 * session cookie on the server, so the first paint already has the right
 * chrome (owner, 2026-12-09).
 */
export default async function ProfileLayout({ children }: { children: React.ReactNode }) {
  const signedIn = holdsSessionCookie((await headers()).get("cookie"));
  return <ProfileShell signedIn={signedIn}>{children}</ProfileShell>;
}
