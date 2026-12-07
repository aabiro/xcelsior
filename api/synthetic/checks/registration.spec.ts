/**
 * registration — a new customer can sign up, verify their address, use the
 * account, and delete it.
 *
 * The vital lane's signup check stops short of making an account, because a
 * real sign-up alerts the owner on Telegram, sends a live-feed event and two
 * emails, and can send a Meta conversion event. This one makes a real account
 * through the real endpoints and sets off none of that: it signs up with the
 * server's synthetic key (SYNTHETIC_SIGNUP_KEY, the server's
 * XCELSIOR_SYNTHETIC_SIGNUP_KEY) and a synthetic-canary+<id>@example.com
 * address, which together mark the account as the monitor's
 * (core/synthetic_accounts.py). The server hands back the verification token
 * instead of mailing it, and the check verifies through the real endpoint.
 *
 * It then proves what a customer would find: an unverified account cannot
 * sign in, a verified one can, it is the account it signed up as, it has an
 * empty wallet of its own, and deleting it ends its session. A run that dies
 * before deleting the account leaves it to the server's janitor, which deletes
 * canary accounts two hours after they were made.
 *
 * It runs every SYNTHETIC_SIGNUP_EVERY_HOURS hours (default 3) in the first
 * half of the hour, or on every run started by hand, and skips without the
 * key. It uses three of the ten sign-in attempts an IP has per five minutes.
 */
import { randomBytes } from "node:crypto";
import { test, expect, json, mask } from "../lib/api";
import { settings } from "../lib/env";

const KEY = (process.env.SYNTHETIC_SIGNUP_KEY ?? "").trim();
const EVERY_HOURS = Math.max(1, Number(process.env.SYNTHETIC_SIGNUP_EVERY_HOURS || 3));

function due(now = new Date()): boolean {
  if (process.env.SYNTHETIC_CANARY_NOW === "1") return true;
  return now.getUTCHours() % EVERY_HOURS === 0 && now.getUTCMinutes() < 30;
}

type Wallet = { customer_id: string; balance_micros: number; total_deposited_micros: number };

test("a new account signs up, verifies its address, works, and is deleted", async ({ playwright }) => {
  test.skip(!KEY, "no synthetic sign-up key (SYNTHETIC_SIGNUP_KEY): without it a sign-up would alert and mail as a real one");
  test.skip(!due(), `the registration canary runs every ${EVERY_HOURS} h, in the first half of the hour`);
  test.setTimeout(6 * 60_000);
  mask(KEY);

  const id = randomBytes(8).toString("hex");
  const email = `synthetic-canary+${id}@example.com`;
  const password = `Synthetic-${randomBytes(12).toString("base64url")}-Aa9!`;
  mask(password);
  const anon = await playwright.request.newContext({
    baseURL: settings.baseUrl,
    extraHTTPHeaders: { "X-Xcelsior-Synthetic": "1" },
  });
  let token = "";
  let deleted = false;
  try {
    const signup = await json<{ synthetic?: boolean; verification_token?: string; email_verification_required?: boolean }>(
      await anon.post("/api/auth/register", {
        data: { email, password, name: "Synthetic monitor" },
        headers: { "X-Xcelsior-Synthetic-Signup": KEY },
      }),
      200,
      "signing up",
    );
    expect(
      signup.synthetic,
      "the server took the sign-up as a real one, so it alerted and mailed: the key here and XCELSIOR_SYNTHETIC_SIGNUP_KEY on the server differ",
    ).toBe(true);
    expect(signup.email_verification_required, "a new account did not need its address verified").toBe(true);
    const verification = signup.verification_token ?? "";
    expect(verification, "the monitor's sign-up came back without its verification token").toBeTruthy();
    mask(verification);

    const early = await anon.post("/api/auth/login", { data: { email, password } });
    expect(early.status(), "an account whose address is not verified signed in").toBe(403);

    const verified = await json<{ access_token?: string }>(
      await anon.post("/api/auth/verify-email", { data: { token: verification } }),
      200,
      "verifying the address",
    );
    token = verified.access_token ?? "";
    expect(token, "verifying the address did not sign the customer in").toBeTruthy();
    mask(token);
    const auth = { Authorization: `Bearer ${token}` };

    const me = await json<{ user?: { email?: string; customer_id?: string } }>(
      await anon.get("/api/auth/me", { headers: auth }),
      200,
      "reading the new account",
    );
    expect(me.user?.email, "the new session is another account's").toBe(email);
    const customerId = me.user?.customer_id ?? "";
    expect(customerId, "the new account has no customer id").toBeTruthy();

    const { wallet } = await json<{ wallet: Wallet }>(
      await anon.get(`/api/billing/wallet/${customerId}`, { headers: auth }),
      200,
      "reading the new account's wallet",
    );
    expect(wallet.customer_id, "the new account was shown another customer's wallet").toBe(customerId);
    expect(wallet.balance_micros, "a new account's wallet is not empty").toBe(0);

    const removal = await anon.delete("/api/auth/me", { headers: { ...auth, "Idempotency-Key": `synthetic-canary-${id}` } });
    expect(removal.status(), `deleting the account answered ${removal.status()}`).toBe(202);
    deleted = true;

    // Deletion runs in the background (every 30 s); the session ends with it.
    let status = 200;
    const by = Date.now() + 3 * 60_000;
    while (Date.now() < by) {
      status = (await anon.get("/api/auth/me", { headers: auth })).status();
      if (status === 401) break;
      await new Promise((r) => setTimeout(r, 10_000));
    }
    expect(status, "three minutes after the account was deleted, its session still works").toBe(401);
  } finally {
    if (token && !deleted) {
      await anon.delete("/api/auth/me", {
        headers: { Authorization: `Bearer ${token}`, "Idempotency-Key": `synthetic-canary-${id}` },
      });
    }
    await anon.dispose();
  }
});
