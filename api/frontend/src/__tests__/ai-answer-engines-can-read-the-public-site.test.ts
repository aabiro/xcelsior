import { describe, expect, it } from "vitest";
import robots from "@/app/robots";
import { AI_ANSWER_CRAWLERS } from "@/lib/ai-crawlers";

type Rule = { allow: boolean; path: string };

/** robots.txt text in the order Next.js writes it from app/robots.ts. */
function render(): string {
  const { rules, sitemap } = robots();
  const lines: string[] = [];
  for (const rule of Array.isArray(rules) ? rules : [rules]) {
    for (const agent of [rule.userAgent ?? "*"].flat()) lines.push(`User-Agent: ${agent}`);
    for (const path of [rule.allow ?? []].flat()) lines.push(`Allow: ${path}`);
    for (const path of [rule.disallow ?? []].flat()) lines.push(`Disallow: ${path}`);
    lines.push("");
  }
  if (sitemap) lines.push(`Sitemap: ${sitemap}`);
  return lines.join("\n");
}

/**
 * RFC 9309: a crawler obeys the groups that name it (merged), or `*` when none
 * does; the longest matching path wins, and an equal Allow beats a Disallow.
 */
function allowed(text: string, agent: string, path: string): boolean {
  const groups: { agents: string[]; rules: Rule[] }[] = [];
  let current: { agents: string[]; rules: Rule[] } | null = null;
  for (const raw of text.split("\n")) {
    const line = raw.replace(/#.*/, "").trim();
    const match = /^([A-Za-z-]+)\s*:\s*(.*)$/.exec(line);
    if (!match) continue;
    const [, field, value] = match;
    const key = field.toLowerCase();
    if (key === "user-agent") {
      if (!current || current.rules.length) groups.push((current = { agents: [], rules: [] }));
      current.agents.push(value.toLowerCase());
    } else if (current && (key === "allow" || key === "disallow")) {
      current.rules.push({ allow: key === "allow", path: value });
    }
  }
  const named = groups.filter((g) => g.agents.includes(agent.toLowerCase()));
  const rules = (named.length ? named : groups.filter((g) => g.agents.includes("*"))).flatMap((g) => g.rules);
  const hits = rules.filter((r) => r.path && path.startsWith(r.path));
  if (!hits.length) return true;
  const longest = Math.max(...hits.map((r) => r.path.length));
  return hits.some((r) => r.path.length === longest && r.allow);
}

// The block Cloudflare's managed robots.txt puts in front of the site's own file.
const MANAGED_BLOCK = ["GPTBot", "ClaudeBot", "Google-Extended", "Applebot-Extended", "Amazonbot", "meta-externalagent"]
  .map((agent) => `User-agent: ${agent}\nDisallow: /`)
  .join("\n\n");

describe("AI answer engines can read the public site", () => {
  it("names every answer engine's crawler with the public site allowed", () => {
    const text = render();
    for (const agent of AI_ANSWER_CRAWLERS) {
      expect(text).toContain(`User-Agent: ${agent}`);
      expect(allowed(text, agent, "/pricing")).toBe(true);
      expect(allowed(text, agent, "/llms.txt")).toBe(true);
    }
  });

  it("keeps the signed-in app and the API out of every crawler's reach", () => {
    const text = render();
    for (const agent of [...AI_ANSWER_CRAWLERS, "Googlebot"]) {
      expect(allowed(text, agent, "/dashboard/billing")).toBe(false);
      expect(allowed(text, agent, "/api/pricing/reference")).toBe(false);
    }
  });

  it("still lets them in when a managed block for them is put in front of the file", () => {
    const text = `${MANAGED_BLOCK}\n\n${render()}`;
    for (const agent of ["GPTBot", "ClaudeBot", "Google-Extended"]) {
      expect(allowed(text, agent, "/")).toBe(true);
      expect(allowed(text, agent, "/pricing")).toBe(true);
    }
  });

  it("names the three crawlers a public AI-readiness grade checks", () => {
    expect(AI_ANSWER_CRAWLERS).toEqual(expect.arrayContaining(["GPTBot", "ClaudeBot", "Google-Extended", "PerplexityBot"]));
  });
});
