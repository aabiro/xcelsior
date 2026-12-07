/**
 * session — a sign-in issues a session cookie a script on another site cannot
 * read or send, and signing out really ends that session.
 *
 * A sign-out that leaves the token working, or a cookie without Secure,
 * HttpOnly or SameSite, breaks with no visible symptom; customers find out
 * when an account is taken over. Uses its own sign-in (the shared one is
 * never revoked), so it costs one of the ten sign-ins an IP has per five
 * minutes.
 */
import { test, expect, json, mask } from "../lib/api";
import { requireAccount, settings } from "../lib/env";

test("a fresh sign-in sets a safe session cookie, and signing out revokes it", async ({ playwright, session }) => {
  const { email, password } = requireAccount();
  const http = await playwright.request.newContext({
    baseURL: settings.baseUrl,
    extraHTTPHeaders: { "X-Xcelsior-Synthetic": "1" },
  });
  try {
    const login = await http.post("/api/auth/login", { data: { email, password } });
    const body = await json<{ access_token?: string }>(login, 200, "a fresh sign-in");
    const token = body.access_token ?? "";
    mask(token);
    expect(token, "the sign-in answered without a token").toBeTruthy();

    const cookie = login
      .headersArray()
      .filter((h) => h.name.toLowerCase() === "set-cookie")
      .map((h) => h.value)
      .find((value) => value.startsWith("xcelsior_session="));
    expect(cookie, "the sign-in set no xcelsior_session cookie").toBeTruthy();
    const flags = (cookie ?? "").split(";").slice(1).map((part) => part.trim().toLowerCase());
    expect(flags, "the session cookie is not Secure").toContain("secure");
    expect(flags, "the session cookie is readable by page scripts (no HttpOnly)").toContain("httponly");
    expect(
      flags.some((f) => f === "samesite=lax" || f === "samesite=strict"),
      `the session cookie can be sent by other sites (${flags.find((f) => f.startsWith("samesite")) ?? "no SameSite"})`,
    ).toBe(true);

    const bearer = { Authorization: `Bearer ${token}` };
    const me = await json<{ user?: { email?: string } }>(await session.anon.get("/api/auth/me", { headers: bearer }));
    expect(me.user?.email?.toLowerCase(), "the new session belongs to someone else").toBe(email.toLowerCase());

    const logout = await session.anon.post("/api/auth/logout", { headers: bearer });
    expect(logout.status(), "sign-out").toBeLessThan(300);
    const after = await session.anon.get("/api/auth/me", { headers: bearer });
    expect(after.status(), "the token still works after signing out").toBe(401);
  } finally {
    await http.dispose();
  }
});

test("a wrong password is refused, not answered with a session", async ({ session }) => {
  // One more sign-in attempt per run (the API counts failures too); the
  // password can never be the account's, and the refusal must be a 401.
  const { email } = requireAccount();
  const res = await session.anon.post("/api/auth/login", {
    data: { email, password: `synthetic-wrong-${Math.random().toString(36).slice(2, 12)}` },
  });
  const body = await res.text();
  expect(body, "a wrong password was answered with a token").not.toMatch(/"access_token"\s*:\s*"[^"]+"/);
  expect(res.status(), `a wrong password answered ${res.status()}`).toBe(401);
});
