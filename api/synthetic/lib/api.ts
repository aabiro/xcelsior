import { test as base, expect, type APIRequestContext, type APIResponse } from "@playwright/test";
import { readFileSync, writeFileSync } from "node:fs";
import { requireAccount, requireTenantB, SESSION_FILE, settings } from "./env";

export type Session = {
  /** Authenticated as the test account. */
  api: APIRequestContext;
  /** No credentials at all: what a stranger, or a logged-out page, gets. */
  anon: APIRequestContext;
  token: string;
  userId: string;
  customerId: string;
  email: string;
};

/** A body excerpt for an assertion message, with anything token-shaped removed. */
export function excerpt(text: string, max = 300): string {
  return text
    .replace(/("(?:access_token|refresh_token|token|password|secret)"\s*:\s*")[^"]*"/gi, '$1<redacted>"')
    .replace(/\b(xk_|xcs_|sk_live_|sk_test_)[A-Za-z0-9_-]+/g, "$1<redacted>")
    .slice(0, max);
}

/** The response as JSON, after asserting its status — with the body in the message when it is wrong. */
export async function json<T = Record<string, unknown>>(
  response: APIResponse,
  expected: number | number[] = 200,
  what = "",
): Promise<T> {
  const statuses = Array.isArray(expected) ? expected : [expected];
  const text = await response.text();
  const label = what || new URL(response.url()).pathname;
  expect(statuses, `${label} answered ${response.status()}: ${excerpt(text)}`).toContain(response.status());
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new Error(`${label} answered ${response.status()} with a body that is not JSON: ${excerpt(text)}`);
  }
}

/**
 * Keep a credential out of the run log. The repository is public and so are
 * its Actions logs; GitHub masks the secrets it was given, but not a token the
 * suite obtains while it runs, so register each one as it appears.
 */
export function mask(secret: string | null | undefined): void {
  if (secret && process.env.GITHUB_ACTIONS === "true") console.log(`::add-mask::${secret}`);
}

const USER_AGENT = "XcelsiorSyntheticMonitor/1.0 (+https://github.com/aabiro/xcelsior/tree/main/api/synthetic)";

/**
 * One API sign-in per run, shared by every worker. Playwright starts a fresh
 * worker after any failure, and a worker-scoped login would sign in again each
 * time: one real failure became a burst of logins, and the per-IP auth limit
 * (10 per five minutes) then failed everything else with 429.
 */
const TOKEN_FILE = SESSION_FILE.replace(/\.json$/, "-api.json");

type Cached = { token: string; user: Record<string, string> };

async function cachedLogin(
  anon: APIRequestContext,
  account: { email: string; password: string } = requireAccount(),
  file = TOKEN_FILE,
  who = "the test account",
): Promise<Cached> {
  try {
    const cached = JSON.parse(readFileSync(file, "utf8")) as Cached;
    mask(cached.token);
    const me = await anon.get("/api/auth/me", { headers: { Authorization: `Bearer ${cached.token}` } });
    if (me.status() === 200 && ((await me.json()) as { user?: unknown }).user) return cached;
  } catch {
    // No cached session yet, or an unreadable one: sign in below.
  }
  const { email, password } = account;
  const login = await anon.post("/api/auth/login", { data: { email, password } });
  const body = await json<{ access_token?: string; user?: Record<string, string> }>(
    login,
    200,
    `API login as ${who}`,
  );
  expect(body.access_token, "login answered 200 without an access token").toBeTruthy();
  expect(body.user?.customer_id, "login answered without a customer id").toBeTruthy();
  const cached = { token: body.access_token!, user: body.user ?? {} };
  mask(cached.token);
  writeFileSync(file, JSON.stringify(cached), { mode: 0o600 });
  return cached;
}

/** A second, unrelated customer: what the test account must never reach. */
export type Tenant = { api: APIRequestContext; userId: string; customerId: string; email: string };

/** Sign in as the second test customer (once per run, cached like the first). */
export async function tenantB(playwright: { request: { newContext: (o: object) => Promise<APIRequestContext> } }): Promise<Tenant> {
  const context = (headers: Record<string, string> = {}) =>
    playwright.request.newContext({
      baseURL: settings.baseUrl,
      userAgent: USER_AGENT,
      extraHTTPHeaders: { "X-Xcelsior-Synthetic": "1", ...headers },
    });
  const signIn = await context();
  const { token, user } = await cachedLogin(
    signIn,
    requireTenantB(),
    TOKEN_FILE.replace(/-api\.json$/, "-tenant-b.json"),
    "the second test customer",
  ).finally(() => signIn.dispose());
  return {
    api: await context({ Authorization: `Bearer ${token}` }),
    userId: String(user.user_id ?? ""),
    customerId: String(user.customer_id ?? ""),
    email: String(user.email ?? ""),
  };
}

export const test = base.extend<object, { session: Session }>({
  session: [
    async ({ playwright }, use) => {
      const stranger = () =>
        playwright.request.newContext({
          baseURL: settings.baseUrl,
          userAgent: USER_AGENT,
          extraHTTPHeaders: { "X-Xcelsior-Synthetic": "1" },
        });
      // Signing in through `anon` left the login's session cookie in its jar,
      // so on a fresh runner the "stranger" was the test account. A worker
      // restarted after any failure reuses the cached token, skips the login,
      // and its `anon` really is anonymous, so the same check answered
      // differently within one run (the serverless catalog went 401 behind
      // every real failure earlier in the run). The login gets its own context.
      const signIn = await stranger();
      const { token, user } = await cachedLogin(signIn).finally(() => signIn.dispose());
      const anon = await stranger();
      const api = await playwright.request.newContext({
        baseURL: settings.baseUrl,
        userAgent: USER_AGENT,
        extraHTTPHeaders: { Authorization: `Bearer ${token}`, "X-Xcelsior-Synthetic": "1" },
      });
      await use({
        api,
        anon,
        token,
        userId: String(user.user_id ?? ""),
        customerId: String(user.customer_id ?? ""),
        email: String(user.email ?? settings.email),
      });
      await api.dispose();
      await anon.dispose();
    },
    { scope: "worker" },
  ],
});

export { expect };
