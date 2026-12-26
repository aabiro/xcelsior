"use client";

import { useEffect } from "react";
import { useAuth } from "@/lib/auth";

/** core/site_presence.py counts a person until two of these are missed. */
export const BEAT_MS = 30_000;

/**
 * Says this page is open, for the "People online" figure on the admin overview.
 * It stores nothing on the device and sends nothing about the visitor. A hidden
 * tab stops, and an admin's own pages never report.
 */
export function SitePresence() {
  const { user, loading } = useAuth();
  const silent = loading || user?.is_admin === true || user?.role === "admin";

  useEffect(() => {
    if (silent) return;
    let timer: number | undefined;
    const beat = () => {
      // A missed report only makes the count late, so it is never shown or retried.
      void fetch("/api/presence/beat", { method: "POST", credentials: "include" }).catch(() => {});
    };
    const follow = () => {
      window.clearInterval(timer);
      timer = undefined;
      if (document.visibilityState !== "visible") return;
      beat();
      timer = window.setInterval(beat, BEAT_MS);
    };
    follow();
    document.addEventListener("visibilitychange", follow);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", follow);
    };
  }, [silent]);

  return null;
}
