import { describe, expect, it, vi } from "vitest";
import { act, renderHook, waitFor } from "@testing-library/react";
import releaseFacts from "./release-facts.json";
import {
  HOST_KEEP_PCT,
  MCP_TOOL_COUNT,
  MCP_TOOL_COUNT_FLOOR,
  TAKE_RATE_PCT,
  VERIFICATION_CHECK_COUNT,
  withMcpToolCount,
} from "./mcp-tool-count";
import { LocaleProvider, useLocale } from "./locale";
import { createTranslator } from "./i18n/server";
import { getAllPosts, getPostBySlug } from "./blog";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ refresh: vi.fn() }),
  usePathname: () => "/mcp",
}));

// release-facts.json is written from api/mcp/tool-surface.json; the Python test
// tests/test_release_facts.py holds the two together. This one holds every page
// to the file.
describe("MCP tool count", () => {
  it("is the published surface's count, with no other source", () => {
    expect(MCP_TOOL_COUNT).toBe(releaseFacts.mcpToolCount);
    expect(Number.isSafeInteger(MCP_TOOL_COUNT) && MCP_TOOL_COUNT > 0).toBe(true);
    expect(withMcpToolCount("{mcpToolCount} tools")).toBe(`${MCP_TOOL_COUNT} tools`);
  });

  it("rounds down to the ten for prose, so \"80+ tools\" stays true as tools are added", () => {
    expect(MCP_TOOL_COUNT_FLOOR).toBe(releaseFacts.mcpToolCountFloor);
    expect(MCP_TOOL_COUNT_FLOOR).toBe(Math.floor(MCP_TOOL_COUNT / 10) * 10);
    expect(withMcpToolCount("{mcpToolCountFloor}+ tools")).toBe(`${MCP_TOOL_COUNT_FLOOR}+ tools`);
  });

  it("reaches the English and French copy, server-rendered and client-side, and the blog", async () => {
    const n = String(MCP_TOOL_COUNT_FLOOR);
    const { result } = renderHook(() => useLocale(), { wrapper: LocaleProvider });
    expect(result.current.t("home.cmp_agents_x")).toMatch(new RegExp(`^${n}\\+ tools`));
    act(() => result.current.toggleLocale());
    await waitFor(() => expect(result.current.t("home.cmp_agents_x")).toMatch(new RegExp(`^Plus de ${n} outils`)));
    expect(createTranslator("en")("home.cmp_agents_x")).toMatch(new RegExp(`^${n}\\+ tools`));
    expect(createTranslator("fr")("home.cmp_agents_x")).toMatch(new RegExp(`^Plus de ${n} outils`));
    const post = getPostBySlug("mcp-server-release");
    expect(post?.title).toContain(`${n}+ Scoped Tools`);
    expect(post?.content).toContain(`${n}+ scoped tools`);
    expect(post?.content).not.toContain("{mcpToolCount");
    expect(getAllPosts().find((entry) => entry.slug === post?.slug)?.title).toBe(post?.title);
  });
});

describe("verification check count", () => {
  it("is hosts/verification.py's count, and the comparison table quotes it", () => {
    expect(VERIFICATION_CHECK_COUNT).toBe(releaseFacts.verificationCheckCount);
    expect(Number.isSafeInteger(VERIFICATION_CHECK_COUNT) && VERIFICATION_CHECK_COUNT > 0).toBe(true);
    const n = String(VERIFICATION_CHECK_COUNT);
    expect(createTranslator("en")("home.cmp_verification_x")).toBe(`${n} checks`);
    expect(createTranslator("fr")("home.cmp_verification_x")).toBe(`${n} vérifications`);
  });
});

describe("what a host keeps", () => {
  it("is the one take rate from the release facts, filled into English and French copy", () => {
    expect(TAKE_RATE_PCT).toBe(releaseFacts.takeRatePct);
    expect(HOST_KEEP_PCT).toBe(releaseFacts.hostKeepPct);
    expect(TAKE_RATE_PCT + HOST_KEEP_PCT).toBe(100);
    for (const locale of ["en", "fr"] as const) {
      const t = createTranslator(locale);
      for (const key of ["features.payouts_desc", "features.prod_hosting_b1", "terms.s6_p1"]) {
        expect(t(key)).toContain(`${HOST_KEEP_PCT}`);
        expect(t(key)).not.toMatch(/\{(hostKeepPct|takeRatePct|keep)/);
      }
      expect(t("terms.s6_p1")).toContain(`${TAKE_RATE_PCT}`);
    }
  });
});
