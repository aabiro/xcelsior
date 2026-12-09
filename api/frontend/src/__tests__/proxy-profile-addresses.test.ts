import { describe, expect, it } from "vitest";
import { NextRequest } from "next/server";
import { proxy } from "@/proxy";

// A profile has one address, /@handle. The page behind it is the route
// /u/[handle]; /@handle/badge.svg is the API's README badge.

async function load(pathname: string) {
  return proxy(new NextRequest(`https://xcelsior.ca${pathname}`));
}

const rewriteOf = (response: Response) => response.headers.get("x-middleware-rewrite");

describe("profile addresses", () => {
  it("serves /@handle from the profile route, keeping the query", async () => {
    const response = await load("/@kestrel?tab=gpus");
    expect(rewriteOf(response)).toBe("https://xcelsior.ca/u/kestrel?tab=gpus");
    expect(response.headers.get("location")).toBeNull();
  });

  it("understands an @ the browser encoded", async () => {
    expect(rewriteOf(await load("/%40kestrel"))).toBe("https://xcelsior.ca/u/kestrel");
  });

  it("never lets a shared cache keep one visitor's copy of a profile", async () => {
    const response = await load("/@kestrel");
    expect(response.headers.get("cache-control")).toContain("no-store");
    expect(response.headers.get("content-security-policy")).toContain("default-src 'self'");
  });

  it("sends the README badge to the API", async () => {
    const rewrite = rewriteOf(await load("/@kestrel/badge.svg"));
    expect(rewrite).toMatch(/\/api\/profiles\/kestrel\/badge\.svg$/);
  });

  it("redirects the route's own address to /@handle with a 308", async () => {
    const response = await load("/u/kestrel?ref=readme");
    expect(response.status).toBe(308);
    expect(response.headers.get("location")).toBe("https://xcelsior.ca/@kestrel?ref=readme");
  });

  it("leaves the share card image under the route alone", async () => {
    const response = await load("/u/kestrel/opengraph-image-1a2b3c");
    expect(response.headers.get("location")).toBeNull();
    expect(rewriteOf(response)).toBeNull();
  });

  it("does not treat other paths as profiles", async () => {
    for (const path of ["/@", "/@kes.trel", "/@kestrel/gpus", "/users/kestrel"]) {
      const response = await load(path);
      expect(rewriteOf(response)).toBeNull();
      expect(response.headers.get("location")).toBeNull();
    }
  });
});
