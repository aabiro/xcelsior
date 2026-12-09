import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("next/headers", () => ({ headers: async () => new Headers() }));
vi.mock("@/lib/blog", () => ({ getAllPosts: () => [] }));
vi.mock("@/lib/receipt-pages", () => ({ fetchReceiptPages: async () => null }));

import sitemap from "@/app/sitemap";

afterEach(() => vi.unstubAllGlobals());

describe("the sitemap lists public profiles", () => {
  it("lists each published profile at its /@ address", async () => {
    const items = [
      { handle: "kestrel", kind: "member", updated_at: "2026-12-01T00:00:00Z" },
      { handle: "northwind", kind: "partner", updated_at: "2026-12-02T00:00:00Z" },
    ];
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ items }), { status: 200 })));
    const urls = (await sitemap()).map((entry) => entry.url);
    expect(urls).toContain("https://xcelsior.ca/@kestrel");
    expect(urls).toContain("https://xcelsior.ca/@northwind");
  });

  it("still lists every other page when the profile index cannot be read", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("down", { status: 503 })));
    const urls = (await sitemap()).map((entry) => entry.url);
    expect(urls).toContain("https://xcelsior.ca/pricing");
    expect(urls.some((url) => url.includes("/@"))).toBe(false);
  });
});
