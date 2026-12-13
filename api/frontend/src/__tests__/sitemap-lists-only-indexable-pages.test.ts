import fs from "fs";
import path from "path";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("next/headers", () => ({ headers: async () => new Headers() }));
vi.mock("@/lib/blog", () => ({ getAllPosts: () => [] }));
vi.mock("@/lib/receipt-pages", () => ({ fetchReceiptPages: async () => null }));

import robots from "@/app/robots";
import sitemap from "@/app/sitemap";

afterEach(() => vi.unstubAllGlobals());

describe("the sitemap and robots rules describe the pages that exist", () => {
  it("lists the public pages and leaves out the noindex sign-in pages", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("down", { status: 503 })));
    const urls = (await sitemap()).map((entry) => entry.url);
    expect(urls).toEqual(expect.arrayContaining([
      "https://xcelsior.ca/security",
      "https://xcelsior.ca/status",
      "https://xcelsior.ca/gpu-availability",
      "https://xcelsior.ca/mcp",
    ]));
    // /login and /register are privatePageMetadata (noindex).
    expect(urls).not.toContain("https://xcelsior.ca/login");
    expect(urls).not.toContain("https://xcelsior.ca/register");
  });

  it("serves robots.txt from app/robots.ts alone", () => {
    // A file in public/ wins over the route in production and makes `next dev`
    // answer 500, so the route's disallow rules never reached a crawler.
    expect(fs.existsSync(path.join(process.cwd(), "public", "robots.txt"))).toBe(false);
    const rules = robots().rules;
    const disallow = (Array.isArray(rules) ? rules : [rules]).flatMap((rule) => rule.disallow ?? []);
    expect(disallow).toEqual(expect.arrayContaining(["/dashboard/", "/api/"]));
  });
});
