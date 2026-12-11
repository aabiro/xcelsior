import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";

/**
 * Two registry listings describe one server, under one name.
 *
 * `server.json` is `ca.xcelsior/gpu-cloud`, proven by a DNS record on
 * xcelsior.ca, so the listing is not tied to the monorepo root's README.
 * It also lists the npm package, whose `mcpName` points at it.
 * `server.github.json` is the copy kept for the GitHub registry: remote
 * only, and - since the `io.github.aabiro/xcelsior` twin was retired on
 * 2026-12-10 - it carries the same canonical name. It must never name
 * the retired twin again.
 *
 * They must not drift: same version as package.json (what the live server
 * reports), same remote, same title and description.
 */

const read = (file: string) =>
  JSON.parse(readFileSync(new URL(`../../${file}`, import.meta.url), "utf8")) as Record<string, any>;

const pkg = read("package.json");
const dns = read("server.json");
const github = read("server.github.json");

describe("registry listings", () => {
  it("name the one canonical namespace in both listings", () => {
    expect(dns.name).toBe("ca.xcelsior/gpu-cloud");
    expect(github.name).toBe("ca.xcelsior/gpu-cloud");
  });

  it.each([
    ["server.json", dns],
    ["server.github.json", github],
  ])("%s lists the version the server reports", (_file, listing) => {
    expect(listing.version).toBe(pkg.version);
  });

  it("agree on everything but the name and the npm package", () => {
    const { name: _a, packages: _b, ...dnsRest } = dns;
    const { name: _c, packages: _d, ...githubRest } = github;
    expect(dnsRest).toEqual(githubRest);
  });

  it("list the npm package only where its mcpName points", () => {
    const cli = JSON.parse(
      readFileSync(new URL("../../../mcp-cli/package.json", import.meta.url), "utf8"),
    ) as { name: string; mcpName: string };
    // The DNS listing lists the package, and the package's mcpName names it.
    expect(
      (dns.packages ?? []).some(
        (p: { identifier?: string }) => p.identifier === cli.name,
      ),
    ).toBe(true);
    expect(cli.mcpName).toBe(dns.name);
    // The GitHub copy is remote-only by design, so it lists no package.
    expect(github.packages ?? []).toEqual([]);
    // The registry refuses a package whose mcpName names another server:
    // any listing that does list the package must be the one it names.
    for (const listing of [dns, github]) {
      const listsIt = (listing.packages ?? []).some(
        (p: { identifier?: string }) => p.identifier === cli.name,
      );
      if (listsIt) expect(listing.name).toBe(cli.mcpName);
    }
  });
});
