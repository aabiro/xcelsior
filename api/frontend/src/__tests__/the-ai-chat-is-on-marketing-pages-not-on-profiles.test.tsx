import { describe, it, expect } from "vitest";
import { marketingChatShown } from "@/components/marketing/MarketingShell";

// The owner: the chat belongs on the marketing pages, not on profile pages (2026-12-09).
describe("where the AI chat button appears", () => {
  it("is on the marketing pages", () => {
    for (const path of ["/", "/pricing", "/gpus", "/docs", "/mcp"]) expect(marketingChatShown(path)).toBe(true);
  });

  it("is not on a public profile, by its address or the route behind it", () => {
    for (const path of ["/@kestrel", "/%40kestrel", "/u/kestrel"]) expect(marketingChatShown(path)).toBe(false);
  });

  it("is not on the admins' sample profiles", () => {
    expect(marketingChatShown("/sample-profile")).toBe(false);
  });

  it("is not on the legal pages", () => {
    expect(marketingChatShown("/privacy")).toBe(false);
    expect(marketingChatShown("/terms")).toBe(false);
  });
});
