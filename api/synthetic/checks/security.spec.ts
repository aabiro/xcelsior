/**
 * security — the protections a browser enforces for us are still switched on:
 * HTTPS only (redirect and HSTS), pages that cannot be framed or sniffed, an
 * API that another site cannot read with a visitor's cookies, and a CSRF
 * guard that refuses a cross-site write.
 *
 * Each of these is one header or one middleware line, set in nginx, Next.js
 * or the API, and each fails silently: the site looks exactly the same with
 * them gone. Lower-stakes header gaps are the sweep's `hardening` check.
 */
import { test, expect } from "../lib/api";
import { settings } from "../lib/env";
import { expectNone } from "../lib/problems";

const EVIL = "https://evil.example";
const httpsBase = settings.baseUrl.startsWith("https://");

test("pages carry the headers that stop framing, sniffing and downgrades", async ({ request }) => {
  const wrong: string[] = [];
  for (const path of ["/", "/login", "/pricing"]) {
    const res = await request.get(path, { maxRedirects: 0 });
    const h = res.headers();
    if (res.status() >= 400) wrong.push(`${path} answered ${res.status()}`);
    if (httpsBase) {
      const maxAge = Number(/max-age=(\d+)/.exec(h["strict-transport-security"] ?? "")?.[1] ?? 0);
      if (maxAge < 31_536_000) wrong.push(`${path}: HSTS is "${h["strict-transport-security"] ?? "absent"}"`);
    }
    const ancestors = /frame-ancestors ([^;]+)/.exec(h["content-security-policy"] ?? "")?.[1]?.trim();
    if (!ancestors || !/^('self'|'none')$/.test(ancestors)) wrong.push(`${path}: CSP frame-ancestors is ${ancestors ?? "absent"}`);
    if ((h["x-content-type-options"] ?? "").toLowerCase() !== "nosniff") wrong.push(`${path}: no X-Content-Type-Options nosniff`);
    const referrer = (h["referrer-policy"] ?? "").toLowerCase();
    if (!referrer || /unsafe-url|no-referrer-when-downgrade/.test(referrer)) wrong.push(`${path}: Referrer-Policy is "${referrer || "absent"}"`);
    if (h["x-powered-by"]) wrong.push(`${path}: X-Powered-By reveals "${h["x-powered-by"]}"`);
    if (/\d/.test(h["server"] ?? "")) wrong.push(`${path}: Server header reveals a version ("${h["server"]}")`);
  }
  expectNone(wrong, "missing browser protections");
});

test("plain HTTP is redirected to HTTPS", async ({ request }) => {
  test.skip(!httpsBase, "the base URL is not HTTPS (a local proxy run)");
  const plain = settings.baseUrl.replace(/^https:/, "http:");
  const res = await request.get(`${plain}/pricing`, { maxRedirects: 0 });
  expect([301, 302, 307, 308], `http:// answered ${res.status()} instead of a redirect`).toContain(res.status());
  expect(res.headers()["location"] ?? "", "http:// redirects somewhere other than https://").toMatch(/^https:\/\//);
});

test("another site cannot read the API with a visitor's cookies", async ({ session }) => {
  const wrong: string[] = [];
  const read = await session.api.get("/api/auth/me", { headers: { Origin: EVIL } });
  const preflight = await session.anon.fetch(`/api/billing/wallet/${session.customerId}`, {
    method: "OPTIONS",
    headers: { Origin: EVIL, "Access-Control-Request-Method": "GET", "Access-Control-Request-Headers": "authorization" },
  });
  for (const [name, res] of [["a read", read], ["a preflight", preflight]] as const) {
    const allowed = res.headers()["access-control-allow-origin"] ?? "";
    const credentials = (res.headers()["access-control-allow-credentials"] ?? "").toLowerCase() === "true";
    if (allowed === EVIL) wrong.push(`${name} from ${EVIL} is allowed by CORS`);
    if (allowed === "*" && credentials) wrong.push(`${name}: CORS allows any origin with credentials`);
  }
  expectNone(wrong, "cross-origin reads that CORS allows");
});

test("a write from another site is refused before it reaches the handler", async ({ session }) => {
  // The placement simulator only reads, so even a broken guard changes nothing.
  const res = await session.api.post("/api/v1/placements/simulate", {
    headers: { Origin: EVIL },
    data: { name: "synthetic-monitor-csrf", gpu_model: "RTX 2060", num_gpus: 1 },
  });
  expect(res.status(), `a cross-site POST answered ${res.status()}: the CSRF origin check did not refuse it`).toBe(403);
});
