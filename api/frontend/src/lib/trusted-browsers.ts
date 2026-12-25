/**
 * "Trust this browser": sign-in with the box, and the person's list of
 * trusted browsers in Settings > Security.
 *
 * A trusted browser holds an httpOnly cookie the API sets on sign-in. A
 * stranger who uses up the account's password attempts does not lock that
 * browser out; its own failed attempts count against it alone. The page never
 * sees the cookie, only whether to ask for it.
 */
import { apiFetch, normalizeAuthRedirectPath } from "@/lib/api";
import type { login } from "@/lib/api";

export type SignInResult = Awaited<ReturnType<typeof login>>;

/** Sign in with an email address or a username, and say whether to trust this browser. */
export async function signIn(identifier: string, password: string, trustBrowser: boolean) {
  return apiFetch<SignInResult>("/api/auth/login", {
    method: "POST",
    body: JSON.stringify({ identifier: identifier.trim(), password, trust_browser: trustBrowser }),
  });
}

/** Start an OAuth sign-in; the callback trusts this browser when asked to. */
export async function startOAuthSignIn(
  provider: string,
  redirectPath: string | undefined,
  trustBrowser: boolean,
  loginHint?: string,
) {
  return apiFetch<{ ok: boolean; auth_url: string }>(`/api/auth/oauth/${provider}`, {
    method: "POST",
    body: JSON.stringify({
      redirect: normalizeAuthRedirectPath(redirectPath, "/dashboard"),
      trust_browser: trustBrowser,
      login_hint: loginHint || "",
    }),
  });
}

export type TrustedBrowser = {
  id: string;
  /** "Firefox · Windows", or "" when the User-Agent named neither. */
  label: string;
  created_at: string | null;
  last_used_at: string | null;
  /** The browser making this request. */
  current: boolean;
};

export async function fetchTrustedBrowsers() {
  return apiFetch<{ ok: boolean; browsers: TrustedBrowser[] }>("/api/auth/me/trusted-browsers");
}

export async function removeTrustedBrowser(id: string) {
  return apiFetch<{ ok: boolean }>(`/api/auth/me/trusted-browsers/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

export async function removeAllTrustedBrowsers() {
  return apiFetch<{ ok: boolean; removed: number }>("/api/auth/me/trusted-browsers", {
    method: "DELETE",
  });
}
