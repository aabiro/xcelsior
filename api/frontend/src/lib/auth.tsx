"use client";

import { phIdentify, phReset } from "@/lib/posthog-client";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { ReactNode } from "react";
import { usePathname } from "next/navigation";
import { getMe, logout as apiLogout, refreshToken } from "@/lib/api";
import { needsSessionOnMount } from "@/lib/session-routes";
import { setSessionHint, clearSessionHint, hasSessionHint } from "@/lib/session-hint";
import { forgetPages } from "@/lib/page-memory";

/** Revoke the session server-side then redirect to the login page. */
function forceLogout(reason: string) {
  forgetPages();
  apiLogout()
    .catch(() => {})
    .finally(() => {
      if (typeof window !== "undefined") {
        window.location.href = `/login?reason=${encodeURIComponent(reason)}`;
      }
    });
}

export type BusinessLogoTile = "none" | "light" | "dark";

export interface User {
  user_id: string;
  email: string;
  /** An email change waiting on its confirmation link (absent once expired). */
  pending_email?: string;
  name?: string;
  role: string;
  is_admin?: boolean;
  country?: string;
  province?: string;
  address_line1?: string;
  address_line2?: string;
  city?: string;
  postal_code?: string;
  account_type?: string;
  onboarding_intent?: string;
  profile_complete?: boolean;
  missing_profile_fields?: string[];
  business_name?: string;
  gst_hst_number?: string;
  /** A business account's public face (blank on a personal account). */
  business_display_name?: string;
  business_website?: string;
  business_tagline?: string;
  /** Versioned URL of the business logo, or null when there is none. */
  business_logo_url?: string | null;
  /** The background a transparent logo needs: chosen server-side from the artwork. */
  business_logo_tile?: BusinessLogoTile;
  avatar_url?: string;
  customer_id?: string;
  provider_id?: string;
  team_id?: string | null;
  team_name?: string;
  team_role?: string;
  team_plan?: string;
  billing_customer_id?: string;
  team_can_manage_billing?: boolean;
  team_can_write_instances?: boolean;
  /** The public handle (`xcelsior.ca/@handle`), null until the account claims one. */
  username?: string | null;
  username_changed_at?: string | null;
  /** When the next rename is allowed; null when it is allowed now. */
  can_rename_at?: string | null;
  /** A prefill for an account with no handle (provider login or name); null otherwise. */
  username_suggestion?: string | null;
}

/** Minutes of inactivity before showing the warning banner. */
const IDLE_WARN_MIN = 55;
/** Minutes of inactivity before we stop refreshing (session dies). */
const IDLE_LOGOUT_MIN = 60;

interface AuthState {
  user: User | null;
  loading: boolean;
  /** True when the user has been idle long enough to show the warning. */
  sessionExpiring: boolean;
  /** Call after login/register, fetches user profile via cookie. Returns true when authenticated. */
  login: () => Promise<boolean>;
  /** Silently re-fetch /api/auth/me and update user in context. */
  refreshUser: (options?: { throwOnError?: boolean }) => Promise<void>;
  /** POST /api/auth/logout, clear cookie + state; sign-in then returns to `redirectTo`. */
  logout: (redirectTo?: string) => Promise<void>;
  /** Reset idle timer & refresh token, called from the "Continue Session" banner. */
  continueSession: () => void;
}

const AuthContext = createContext<AuthState>({
  user: null,
  loading: true,
  sessionExpiring: false,
  login: async () => false,
  refreshUser: async () => {},
  logout: async () => {},
  continueSession: () => {},
});

export function AuthProvider({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const [user, setUser] = useState<User | null>(null);
  // Start in the loading state when a session is likely (auth-sensitive route or a
  // prior session hint), so the navbar can show the signed-in state without a flash.
  const [loading, setLoading] = useState(() => needsSessionOnMount(pathname) || hasSessionHint());
  const [sessionExpiring, setSessionExpiring] = useState(false);
  const sessionFetched = useRef(false);

  // Track last user activity timestamp (ms)
  // useRef seeds this once on first render and ignores the value thereafter,
  // so Date.now() here is stable, not an unstable impure read.
  // eslint-disable-next-line react-hooks/purity
  const lastActivity = useRef(Date.now());
  const warnTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const logoutTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const resetIdleTimers = useCallback(() => {
    lastActivity.current = Date.now();
    setSessionExpiring(false);
    if (warnTimer.current) clearTimeout(warnTimer.current);
    if (logoutTimer.current) clearTimeout(logoutTimer.current);
    warnTimer.current = setTimeout(() => setSessionExpiring(true), IDLE_WARN_MIN * 60_000);
    logoutTimer.current = setTimeout(() => {
      // Inactivity exceeded, revoke session server-side and redirect
      clearSessionHint();
      setUser(null);
      phReset("idle");
      forceLogout("idle");
    }, IDLE_LOGOUT_MIN * 60_000);
  }, []);

  // Listen for user activity (only when logged in)
  useEffect(() => {
    if (!user) return;
    const EVENTS = ["mousedown", "keydown", "touchstart", "scroll"] as const;
    // Throttle: only reset if >30 s since last reset.
    // Once the expiry banner is showing, ignore activity, user must
    // explicitly click "Continue Session" to stay logged in.
    const handler = () => {
      if (sessionExpiring) return;
      if (Date.now() - lastActivity.current > 30_000) resetIdleTimers();
    };
    if (!sessionExpiring) resetIdleTimers(); // start timers on login (but don't restart if banner is up)
    EVENTS.forEach((e) => window.addEventListener(e, handler, { passive: true }));
    return () => {
      EVENTS.forEach((e) => window.removeEventListener(e, handler));
      // Only clear the warn timer here, never clear logoutTimer during
      // cleanup because the sessionExpiring state change triggers a re-render
      // whose cleanup runs with the OLD closure (sessionExpiring=false),
      // which would cancel the pending 30-min logout before it fires.
      if (warnTimer.current) clearTimeout(warnTimer.current);
    };
  }, [user, sessionExpiring, resetIdleTimers]);

  const login = useCallback(async (): Promise<boolean> => {
    try {
      const res = await getMe();
      const nextUser = res.user ?? null;
      setUser(nextUser);
      if (nextUser) {
        setSessionHint();
        phIdentify(nextUser.user_id, {
          email: nextUser.email,
          name: nextUser.name,
          role: nextUser.role,
          country: nextUser.country,
          province: nextUser.province,
        });
      } else {
        phReset();
        clearSessionHint();
      }
      return Boolean(nextUser);
    } catch {
      setUser(null);
      return false;
    }
  }, []);

  const refreshUser = useCallback(async (options?: { throwOnError?: boolean }) => {
    try {
      const res = await getMe();
      setUser(res.user);
    } catch (err) {
      // Background refresh keeps the existing session. Profile saves must
      // confirm the updated account before advancing to the next step.
      if (options?.throwOnError) throw err;
    }
  }, []);

  const logout = useCallback(async (redirectTo?: string) => {
    try {
      await apiLogout();
    } catch {
      /* cookie already cleared or network error, fine */
    }
    phReset("logout");
    clearSessionHint();
    forgetPages();
    setUser(null);
    if (typeof window !== "undefined") {
      // Switch account on a plan page signs in again straight back to it.
      // Only a path inside this site; the sign-in page checks it again.
      const back = redirectTo && redirectTo.startsWith("/") && !redirectTo.startsWith("//");
      window.location.href = back ? `/login?redirect=${encodeURIComponent(redirectTo)}` : "/login";
    }
  }, []);

  const continueSession = useCallback(() => {
    resetIdleTimers();
    refreshToken().catch(() => {});
  }, [resetIdleTimers]);

  // Probe session on protected routes. Only block the UI on the first probe -
  // tab changes revalidate in the background without clearing the user.
  useEffect(() => {
    const isInitialProbe = !sessionFetched.current;
    // Probe the session once on first mount regardless of route, so the
    // marketing navbar can reflect signed-in state; afterwards only re-probe on
    // session-sensitive routes (dashboard, auth flows).
    if (!isInitialProbe && !needsSessionOnMount(pathname)) {
      return;
    }
    let cancelled = false;
    if (isInitialProbe) {
      setLoading(true);
    }
    getMe()
      .then((res) => {
        if (!cancelled) {
          const nextUser = res.user ?? null;
          setUser(nextUser);
          if (nextUser) {
            setSessionHint();
            phIdentify(nextUser.user_id, {
              email: nextUser.email,
              name: nextUser.name,
              role: nextUser.role,
              country: nextUser.country,
              province: nextUser.province,
            });
          } else {
            phReset();
            clearSessionHint();
          }
        }
      })
      .catch(() => {
        if (!cancelled && isInitialProbe) {
          setUser(null);
          clearSessionHint();
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
          sessionFetched.current = true;
        }
      });
    return () => {
      cancelled = true;
    };
  }, [pathname]);

  // Periodic session keepalive, refresh token every 10 minutes
  useEffect(() => {
    if (!user) return;
    const id = setInterval(() => {
      // Only refresh if user has been active recently
      if (Date.now() - lastActivity.current < IDLE_LOGOUT_MIN * 60_000) {
        // Silently ignore refresh failures, a network hiccup should not
        // force logout when the user is actively using the app.
        refreshToken().catch(() => {});
      }
    }, 10 * 60 * 1000);
    return () => clearInterval(id);
  }, [user]);

  const value = useMemo(
    () => ({ user, loading, sessionExpiring, login, refreshUser, logout, continueSession }),
    [user, loading, sessionExpiring, login, refreshUser, logout, continueSession],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  return useContext(AuthContext);
}
