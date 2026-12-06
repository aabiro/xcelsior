/**
 * hardening — the lower-stakes protections on every public host: API answers
 * that browsers will not sniff into another type, no server software version
 * handed to scanners, HSTS on every host.
 *
 * Nothing here is an outage, so it never pages; a failure is recorded in the
 * alert ledger and the daily digest until someone fixes it. The protections
 * that are an emergency when they go are the vital `security` check.
 */
import { test, expect } from "../lib/api";
import { settings } from "../lib/env";
import { expectNone } from "../lib/problems";

const MCP = new URL(settings.mcpUrl).origin;

test("API answers cannot be sniffed into another content type", async ({ session }) => {
  const missing: string[] = [];
  for (const [label, url] of [
    ["the API", `${settings.baseUrl}/api/status`],
    ["the MCP edge", `${MCP}/.well-known/oauth-protected-resource`],
  ]) {
    const res = await session.anon.get(url);
    if ((res.headers()["x-content-type-options"] ?? "").toLowerCase() !== "nosniff") missing.push(`${label} (${new URL(url).pathname})`);
  }
  expectNone(missing, "JSON answers without X-Content-Type-Options: nosniff");
});

test("no public host names its server software version", async ({ session }) => {
  const revealed: string[] = [];
  for (const url of [`${settings.baseUrl}/`, `${MCP}/.well-known/oauth-protected-resource`, "https://docs.xcelsior.ca/"]) {
    const res = await session.anon.get(url, { maxRedirects: 0 });
    const server = res.headers()["server"] ?? "";
    if (/\d/.test(server)) revealed.push(`${new URL(url).host}: "${server}"`);
  }
  expectNone(revealed, "Server headers that reveal a version");
});

test("every public host sends HSTS", async ({ session }) => {
  test.skip(!settings.baseUrl.startsWith("https://"), "the base URL is not HTTPS (a local proxy run)");
  const missing: string[] = [];
  for (const url of [`${settings.baseUrl}/`, `${MCP}/.well-known/oauth-protected-resource`, "https://docs.xcelsior.ca/"]) {
    const res = await session.anon.get(url, { maxRedirects: 0 });
    if (!/max-age=\d{7,}/.test(res.headers()["strict-transport-security"] ?? "")) missing.push(new URL(url).host);
  }
  expectNone(missing, "hosts without a long-lived HSTS header");
});
